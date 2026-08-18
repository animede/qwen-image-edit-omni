# -*- coding: utf-8 -*-
"""
Qwen-Image-Edit-2511 パイプライン管理(Edit モデル1つで Edit / T2I / I2I を賄う)。

このリポジトリは 1つの Edit-2511 transformer(GGUF / fp8-lightning / bf16)で
次の3モードをすべて生成できる:
  - Edit : 参照画像 1〜3枚 + プロンプト(QwenImageEditPlusPipeline、Plus 条件付け)
  - T2I  : 参照画像なし(edit_text_only.py のランタイムパッチ済み __call__(image=None))
  - I2I  : 参照画像 1枚 + strength(Edit transformer を参照共有した QwenImageImg2ImgPipeline)

vae / text_encoder / tokenizer / scheduler は Qwen/Qwen-Image 由来を共有する。
モデル重みは ComfyUI ディレクトリ(COMFYUI_DIR)を優先参照し、無ければ HF Hub から
自動ダウンロードする。

ランタイム構成(環境変数):
  QWENIMG_QUANT   : "none"(既定 bf16)/ "gguf-q4_k_m" 等(unsloth配布のGGUFサフィックス)/
                    "fp8-lightning"(bf16にLightning 4steps LoRAをfuseしてfp8_e4m3fnへ圧縮)
  QWENIMG_TE_QUANT: "none"(既定 bf16 text_encoder 約16GB)/ "nf4"(bnb 4bit 約5.5GB)
  QWENIMG_OFFLOAD : "auto"(既定)/ "none" / "group" / "group_lowvram" / "model_cpu"
  QWENIMG_ATTN    : "default"(既定)/ "native" / "flex" / "xformers" 等
  QWENIMG_COMPILE : "0"(既定)/ "1"
  QWENIMG_DEVICE  : "cuda"(既定)
"""
import math
import os
import threading
import time
import traceback

import torch
from accelerate import cpu_offload_with_hook, init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from diffusers import (
    AutoencoderKLQwenImage,
    FlowMatchEulerDiscreteScheduler,
    QwenImageEditPlusPipeline,
    QwenImageImg2ImgPipeline,
    QwenImageTransformer2DModel,
)
from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_qwen_lora_to_diffusers
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import safe_open
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2Tokenizer, Qwen2VLProcessor

# ============================================================================
# モデルパス解決(ComfyUI ローカル優先 + HF Hub 自動DLフォールバック)
# ============================================================================
COMFYUI_DIR = os.environ.get("COMFYUI_DIR", os.path.expanduser("~/ComfyUI"))
COMFYUI_MODELS_DIR = os.path.join(COMFYUI_DIR, "models")

# vae / text_encoder / tokenizer / scheduler の共有元(T2I/I2I/Edit 共通)
BASE_REPO = "Qwen/Qwen-Image"

# --- Edit: Qwen-Image-Edit-2511 transformer(bf16)---
EDIT_TRANSFORMER_PATH = os.path.join(
    COMFYUI_MODELS_DIR, "diffusion_models", "qwen_image_edit_2511_bf16.safetensors"
)
EDIT_TRANSFORMER_HF_REPO = "Comfy-Org/Qwen-Image-Edit_ComfyUI"
EDIT_TRANSFORMER_HF_FILE = "split_files/diffusion_models/qwen_image_edit_2511_bf16.safetensors"

# フォールバック(2511 bf16 が読めない場合、2509 fp8 を使う)
EDIT_TRANSFORMER_FALLBACK_PATH = os.path.join(
    COMFYUI_MODELS_DIR, "diffusion_models", "qwen_image_edit_2509_fp8_e4m3fn.safetensors"
)
EDIT_TRANSFORMER_FALLBACK_HF_REPO = "Comfy-Org/Qwen-Image-Edit_ComfyUI"
EDIT_TRANSFORMER_FALLBACK_HF_FILE = "split_files/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors"
EDIT_TRANSFORMER_FALLBACK_PREFIX = "model.diffusion_model."

# --- Edit: Lightning 4steps LoRA ---
EDIT_LORA_LIGHTNING_PATH = os.path.join(
    COMFYUI_MODELS_DIR, "loras", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
)
EDIT_LORA_LIGHTNING_HF_REPO = "lightx2v/Qwen-Image-Edit-2511-Lightning"
EDIT_LORA_LIGHTNING_HF_FILE = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"

# --- GGUF 量子化 transformer(unsloth 配布。QWENIMG_QUANT=gguf-* で opt-in)---
# GGUF のテンソルキー名は diffusers ネイティブの命名と一致している(prefix変換不要)。
EDIT_GGUF_HF_REPO = "unsloth/Qwen-Image-Edit-2511-GGUF"
EDIT_GGUF_FILENAME_TEMPLATE = "qwen-image-edit-2511-{suffix}.gguf"
EDIT_GGUF_CONFIG_REPO = "Qwen/Qwen-Image-Edit-2511"

FP8_LIGHTNING_QUANT_VALUES = {"fp8-lightning", "fp8_lightning", "fp8lightning"}

# 2511 transformer でも processor は 2509 のものを使う(transformer/config も 2509 側を流用)
EDIT_PROCESSOR_REPO = "Qwen/Qwen-Image-Edit-2509"

NEGATIVE_PROMPT_DEFAULT = ""

# Lightning LoRA 推奨パラメータ(lightx2v 推奨値)
LIGHTNING_SHIFT = 3.0
LIGHTNING_TRUE_CFG_SCALE = 1.0
DEFAULT_SHIFT = None  # None ならスケジューラの事前学習済み既定値を使う


def _resolve_model_path(local_path: str, repo_id: str, repo_filename: str) -> str:
    """ローカル(ComfyUI)にファイルがあればそれを使い、無ければ HF Hub から自動ダウンロードして
    そのキャッシュパスを返す(2回目以降はキャッシュヒットで再ダウンロードしない)。
    """
    if os.path.exists(local_path):
        return local_path
    print(f"[pipeline_manager] {local_path} が見つからないため HF Hub からダウンロードします: "
          f"{repo_id}/{repo_filename}")
    downloaded = hf_hub_download(repo_id=repo_id, filename=repo_filename)
    print(f"[pipeline_manager] ダウンロード完了: {downloaded}")
    return downloaded


# ============================================================================
# 環境変数によるランタイム構成
# ============================================================================
OFFLOAD_MODE_ENV = "QWENIMG_OFFLOAD"
ATTN_BACKEND_ENV = "QWENIMG_ATTN"
COMPILE_ENV = "QWENIMG_COMPILE"
DEVICE_ENV = "QWENIMG_DEVICE"
QUANT_ENV = "QWENIMG_QUANT"
TE_QUANT_ENV = "QWENIMG_TE_QUANT"  # 共有 text_encoder の量子化: "none"(既定 bf16 約16GB)/ "nf4"(bnb 4bit 約5.5GB)

VRAM_FREE_THRESHOLD_GB = float(os.environ.get("QWENIMG_VRAM_FREE_THRESHOLD_GB", "65.0"))
VRAM_LOW_THRESHOLD_GB = float(os.environ.get("QWENIMG_VRAM_LOW_THRESHOLD_GB", "28.0"))
# GGUF量子化 transformer(Q4_K_M で約12〜13GB)使用時は "none" 判定の閾値を下げる。
GGUF_VRAM_FREE_THRESHOLD_GB = float(os.environ.get("QWENIMG_GGUF_VRAM_FREE_THRESHOLD_GB", "35.0"))

# sm_120(Blackwell)でこの環境の sageattention ビルドはカーネル未対応。
KNOWN_GOOD_ATTN_BACKENDS = (
    "default",
    "native",
    "_native_flash",
    "_native_cudnn",
    "_native_efficient",
    "flex",
    "xformers",
)
KNOWN_BAD_ATTN_BACKEND_PREFIXES = ("sage", "_sage")


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class RuntimeConfig:
    """環境変数から読み取るランタイム構成。"""

    def __init__(self):
        self.offload = os.environ.get(OFFLOAD_MODE_ENV, "auto").strip().lower()
        self.attention_backend = os.environ.get(ATTN_BACKEND_ENV, "default").strip().lower()
        self.compile = _env_bool(COMPILE_ENV, False)
        self.device = os.environ.get(DEVICE_ENV, "cuda")
        self.quant = os.environ.get(QUANT_ENV, "none").strip().lower()
        self.te_quant = os.environ.get(TE_QUANT_ENV, "none").strip().lower()

    def __repr__(self):
        return (
            f"RuntimeConfig(offload={self.offload!r}, attention_backend={self.attention_backend!r}, "
            f"compile={self.compile}, device={self.device!r}, quant={self.quant!r}, "
            f"te_quant={self.te_quant!r})"
        )


def quant_suffix(quant: str) -> "str | None":
    """QWENIMG_QUANT の値からGGUFファイル名サフィックス(例: 'gguf-q4_k_m' -> 'Q4_K_M')を得る。
    'none'/空/'bf16'/'fp8-lightning' なら None(GGUF経路ではない)を返す。
    """
    quant = (quant or "none").strip().lower()
    if quant in ("", "none", "off", "bf16", "fp8") or quant in FP8_LIGHTNING_QUANT_VALUES:
        return None
    if quant.startswith("gguf-"):
        quant = quant[len("gguf-"):]
    elif quant.startswith("gguf_"):
        quant = quant[len("gguf_"):]
    return quant.upper()


def is_fp8_lightning_quant(quant: str) -> bool:
    """QWENIMG_QUANT が fp8-lightning(マージ済み高速化オプション)かどうか。"""
    return (quant or "none").strip().lower() in FP8_LIGHTNING_QUANT_VALUES


def _free_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free_bytes, _total_bytes = torch.cuda.mem_get_info()
    return free_bytes / (1024 ** 3)


def _auto_offload_mode(free_gb: float, free_threshold: float = None, low_threshold: float = None) -> str:
    free_threshold = VRAM_FREE_THRESHOLD_GB if free_threshold is None else free_threshold
    low_threshold = VRAM_LOW_THRESHOLD_GB if low_threshold is None else low_threshold
    if free_gb >= free_threshold:
        return "none"
    if free_gb >= low_threshold:
        return "group"
    return "group_lowvram"


_OFFLOAD_ALIASES = {
    "cpu": "model_cpu",
    "cpu_offload": "model_cpu",
    "model": "model_cpu",
    "model_cpu_offload": "model_cpu",
    "group_offload": "group",
    "group_low": "group_lowvram",
    "group_low_vram": "group_lowvram",
    "lowvram": "group_lowvram",
    "low_vram": "group_lowvram",
    "off": "none",
    "cuda": "none",
    "full_cuda": "none",
    "disable": "none",
    "disabled": "none",
}
_VALID_OFFLOAD_MODES = {"model_cpu", "group", "group_lowvram", "none"}


def _resolve_offload_mode(requested: str, free_gb: float, small_transformer_active: bool = False) -> str:
    requested = requested.strip().lower().replace("-", "_")
    requested = _OFFLOAD_ALIASES.get(requested, requested)
    free_threshold = GGUF_VRAM_FREE_THRESHOLD_GB if small_transformer_active else None
    if requested == "auto":
        return _auto_offload_mode(free_gb, free_threshold=free_threshold)
    if requested not in _VALID_OFFLOAD_MODES:
        print(f"[pipeline_manager] unknown {OFFLOAD_MODE_ENV}={requested!r}; falling back to auto")
        return _auto_offload_mode(free_gb, free_threshold=free_threshold)
    if requested in {"group", "group_lowvram", "none"} and not torch.cuda.is_available():
        print(f"[pipeline_manager] CUDA unavailable; {requested} mode falls back to CPU execution")
        return "none"
    return requested


# ============================================================================
# safetensors ストリーミングロード
# ============================================================================
def _load_safetensors_streaming(
    transformer,
    path: str,
    load_device,
    strip_prefix: str = "",
    dtype: torch.dtype = torch.bfloat16,
):
    """safetensors を1テンソルずつ meta model へ流し込み、CPU/GPU の一時ピークを抑える。

    init_empty_weights() で作った meta モデルのパラメータ dtype は既定で float32 のため、
    set_module_tensor_to_device() には必ず dtype= を明示する(でないと fp32 で載り
    RAM/VRAM を本来の2〜4倍消費する)。
    """
    expected_keys = set(transformer.state_dict().keys())
    loaded_keys = set()
    unexpected_keys = []
    load_device = str(load_device)

    with safe_open(path, framework="pt", device=load_device) as f:
        for raw_key in f.keys():
            if raw_key == "__index_timestep_zero__":
                continue
            key = raw_key[len(strip_prefix):] if strip_prefix and raw_key.startswith(strip_prefix) else raw_key
            if key not in expected_keys:
                unexpected_keys.append(key)
                continue
            tensor = f.get_tensor(raw_key)
            set_module_tensor_to_device(transformer, key, load_device, value=tensor, dtype=dtype, clear_cache=False)
            loaded_keys.add(key)
            del tensor

    missing_keys = sorted(expected_keys - loaded_keys)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"transformer state_dict mismatch: missing={len(missing_keys)}, "
            f"unexpected={len(unexpected_keys)}"
        )


def _load_transformer_from_config(
    config_repo: str,
    config_subfolder: str,
    path: str,
    load_device,
    strip_prefix: str = "",
) -> QwenImageTransformer2DModel:
    config = QwenImageTransformer2DModel.load_config(config_repo, subfolder=config_subfolder)
    with init_empty_weights():
        transformer = QwenImageTransformer2DModel.from_config(config)
    _load_safetensors_streaming(transformer, path, load_device, strip_prefix=strip_prefix)
    transformer.eval()
    return transformer


def _load_transformer_gguf(path: str, config_repo: str) -> QwenImageTransformer2DModel:
    """GGUF量子化 transformer をロードする(実機検証済みの引数構成)。

    from_single_file() は既定でCPUにロードする(GGUF量子化テンソルはuint8格納で
    Q4_K_Mで約12GB)。呼び出し側で .to("cuda") すること。
    """
    from diffusers import GGUFQuantizationConfig

    transformer = QwenImageTransformer2DModel.from_single_file(
        path,
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        config=config_repo,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
    )
    transformer.eval()
    return transformer


# ============================================================================
# attention backend / torch.compile
# ============================================================================
def _smoke_test_attention_backend(backend: str, device: str) -> None:
    """カーネル起動時にのみ失敗するバックエンド(sm_120非対応の sage等)を検出する。"""
    from diffusers.models.attention_dispatch import AttentionBackendName, dispatch_attention_fn

    q = torch.randn(1, 4608, 24, 128, dtype=torch.bfloat16, device=device)
    out = dispatch_attention_fn(q, q, q, backend=AttentionBackendName(backend))
    torch.cuda.synchronize()
    del q, out


def apply_attention_backend(transformer, backend: str, device: str = "cuda") -> None:
    backend = (backend or "default").lower()
    if backend in ("default", ""):
        return

    if backend.startswith(KNOWN_BAD_ATTN_BACKEND_PREFIXES):
        print(
            f"[pipeline_manager] warning: attention backend {backend!r} is known to be broken "
            f"on this GPU (sm_120 kernels missing); falling back to default SDPA."
        )
        return

    if backend not in KNOWN_GOOD_ATTN_BACKENDS:
        print(
            f"[pipeline_manager] note: attention backend {backend!r} is not in the "
            f"verified-working list {list(KNOWN_GOOD_ATTN_BACKENDS)}; trying anyway."
        )
    try:
        transformer.set_attention_backend(backend)
        _smoke_test_attention_backend(backend, device)
        print(f"[pipeline_manager] attention backend set to {backend!r}")
    except Exception as e:  # noqa: BLE001
        print(
            f"[pipeline_manager] warning: attention backend {backend!r} is not usable "
            f"({type(e).__name__}: {e}); falling back to default SDPA."
        )
        try:
            transformer.reset_attention_backend()
        except Exception:  # noqa: BLE001
            pass


def apply_compile(transformer, enabled: bool) -> None:
    """transformer を torch.compile する(リージョナルコンパイル優先、失敗時は通常コンパイル)。"""
    if not enabled:
        return
    try:
        transformer.compile_repeated_blocks(fullgraph=False, dynamic=False)
        print("[pipeline_manager] transformer compiled (regional, compile_repeated_blocks)")
        return
    except Exception as e:  # noqa: BLE001
        print(
            f"[pipeline_manager] regional compilation failed ({type(e).__name__}: {e}); "
            f"falling back to plain torch.compile"
        )
        traceback.print_exc()

    try:
        transformer.compile()
        print("[pipeline_manager] transformer compiled (plain torch.compile)")
    except Exception as e:  # noqa: BLE001
        print(f"[pipeline_manager] warning: torch.compile failed ({type(e).__name__}: {e}); continuing uncompiled.")


# ============================================================================
# オフロード適用
# ============================================================================
def _apply_group_offload_to_transformer(transformer, num_blocks: int = 1) -> None:
    print(f"[pipeline_manager] enabling transformer group offload (num_blocks_per_group={num_blocks})")
    transformer.enable_group_offload(
        onload_device=torch.device("cuda"),
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=num_blocks,
        non_blocking=True,
        use_stream=True,
        low_cpu_mem_usage=True,
    )


def _apply_whole_module_swap_offload(module) -> None:
    """module(vae や text_encoder)を使用直前にGPUへ、使用直後にCPUへ丸ごと入れ替える。"""
    _, hook = cpu_offload_with_hook(module, execution_device=torch.device("cuda"))

    def _offload_after_forward(_module, _args, output):
        hook.offload()
        return output

    module.register_forward_hook(_offload_after_forward)


def configure_transformer_offload(transformer, offload_mode: str) -> None:
    """transformer 単体へのオフロード適用(none / group / group_lowvram で共通処理)。
    model_cpu は呼び出し側でパイプライン単位に enable_model_cpu_offload() を使う。
    """
    if offload_mode == "none":
        transformer.to("cuda")
    elif offload_mode == "group":
        _apply_group_offload_to_transformer(transformer)
    elif offload_mode == "group_lowvram":
        _apply_group_offload_to_transformer(transformer)


def configure_shared_offload(vae, text_encoder, offload_mode: str) -> None:
    """共有コンポーネント(vae / text_encoder)へのオフロード適用。プロセス内で一度だけ呼ぶ。"""
    if offload_mode in ("none", "group"):
        vae.to("cuda")
        text_encoder.to("cuda")
    elif offload_mode == "group_lowvram":
        vae.to("cuda")
        _apply_whole_module_swap_offload(text_encoder)


# ============================================================================
# シングルトン状態
# ============================================================================
_lock = threading.Lock()
generation_lock = threading.Lock()  # GPU 生成の排他制御(app.py から利用)

_runtime_config: "RuntimeConfig | None" = None
_offload_mode: "str | None" = None  # プロセス内で一度決定したら使い回す

_shared = {
    "vae": None,
    "text_encoder": None,
    "tokenizer": None,
    "loaded": False,
    "load_time_s": None,
    "te_quant_effective": None,  # 実際に使われたTE量子化方式: None(bf16)/ "nf4"
}

_edit_group = {
    "transformer": None,
    "edit_pipe": None,
    "i2i_pipe": None,  # Edit transformer を参照共有した QwenImageImg2ImgPipeline(Edit-I2I)
    "text_only_call": None,  # 参照画像なし(T2I)用にランタイムパッチした __call__(edit_text_only.py)
    "scheduler": None,
    "processor": None,
    "loaded": False,
    "load_time_s": None,
    "fallback": False,
    "quant": None,
    "lora_available": None,
    "lora_unavailable_reason": None,
    "lightning_merged": False,  # fp8-lightning: LoRAが重みにfuse済みで無効化不可
}


def _get_runtime_config() -> RuntimeConfig:
    global _runtime_config
    if _runtime_config is None:
        _runtime_config = RuntimeConfig()
    return _runtime_config


def _get_offload_mode(small_transformer_active: bool = False) -> str:
    """オフロードモードはプロセス内で一度だけ決定し、以後のロードで使い回す
    (共有コンポーネントへの二重フック登録を避けるため)。
    """
    global _offload_mode
    if _offload_mode is None:
        config = _get_runtime_config()
        free_gb = _free_vram_gb()
        _offload_mode = _resolve_offload_mode(config.offload, free_gb, small_transformer_active=small_transformer_active)
        print(
            f"[pipeline_manager] free VRAM: {free_gb:.1f} GB -> offload_mode={_offload_mode}"
            f"{' (小型transformer向け閾値緩和適用)' if small_transformer_active else ''}"
        )
    return _offload_mode


def _load_text_encoder_nf4():
    """共有 text_encoder を bnb NF4 量子化で直接 GPU へロードする(QWENIMG_TE_QUANT=nf4)。

    常駐 約5.5GB。ただしロード中は bf16 で materialize してから量子化するため一時ピーク
    約13.8GB が乗る(24GB級カードで transformer を先にGPUに載せているとOOMしうる点に注意)。
    device_map={"":0} で直接 GPU 常駐するため、以降 .to() は呼ばないこと(bnb 量子化モデルは移動不可)。
    """
    from transformers import BitsAndBytesConfig

    qc = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_REPO, subfolder="text_encoder", quantization_config=qc, dtype=torch.bfloat16, device_map={"": 0}
    )
    if torch.cuda.is_available():
        print(
            f"[pipeline_manager] text_encoder bnb nf4 loaded "
            f"(QWENIMG_TE_QUANT=nf4, VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB)"
        )
    return text_encoder


def _load_shared_components_locked(small_transformer_active: bool = False):
    """vae / text_encoder / tokenizer を1回だけロードする(呼び出し側でロック保持前提)。"""
    if _shared["loaded"]:
        return
    t0 = time.time()
    offload_mode = _get_offload_mode(small_transformer_active=small_transformer_active)

    print(f"[pipeline_manager] loading shared components (vae/text_encoder/tokenizer) from {BASE_REPO}")
    vae = AutoencoderKLQwenImage.from_pretrained(BASE_REPO, subfolder="vae", torch_dtype=torch.bfloat16)

    # text_encoder のロード方式は QWENIMG_TE_QUANT で分岐する。nf4 は
    # from_pretrained(quantization_config=...) でロード時に直接量子化して GPU 常駐させる
    # (常駐 約5.5GB、ただしロード中は bf16 で materialize してから量子化するため一時ピーク
    # 約13.8GB が乗る)。bf16(none)は従来どおり CPU にロードして configure_shared_offload() で配置する。
    te_quant = _get_runtime_config().te_quant
    text_encoder_is_nf4 = te_quant == "nf4"
    if text_encoder_is_nf4:
        text_encoder = _load_text_encoder_nf4()
    else:
        if te_quant not in ("", "none", "off", "bf16"):
            print(
                f"[pipeline_manager] warning: {TE_QUANT_ENV}={te_quant!r} は未対応です"
                f"(対応値: none / nf4)。bf16 のままロードします"
            )
        text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            BASE_REPO, subfolder="text_encoder", torch_dtype=torch.bfloat16
        )
    tokenizer = Qwen2Tokenizer.from_pretrained(BASE_REPO, subfolder="tokenizer")

    if offload_mode == "model_cpu":
        pass  # パイプライン単位の enable_model_cpu_offload() に任せる
    elif text_encoder_is_nf4:
        # nf4 は device_map={"":0} で既にGPU常駐済み。vae のみ配置する
        # (bnb 量子化モデルへの .to() は避ける)。
        vae.to("cuda")
    else:
        configure_shared_offload(vae, text_encoder, offload_mode)

    _shared["vae"] = vae
    _shared["text_encoder"] = text_encoder
    _shared["tokenizer"] = tokenizer
    _shared["loaded"] = True
    _shared["load_time_s"] = time.time() - t0
    _shared["te_quant_effective"] = "nf4" if text_encoder_is_nf4 else None
    print(f"[pipeline_manager] shared components loaded in {_shared['load_time_s']:.1f}s")


def _t2i_load_device(offload_mode: str):
    if offload_mode == "none":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return "cpu"


def _warn_if_model_cpu_with_quant(quant, offload_mode) -> None:
    """QWENIMG_QUANT(GGUF) と QWENIMG_OFFLOAD=model_cpu の組み合わせは未サポート。
    共有コンポーネントが CPU に取り残されないよう明示的に GPU へ配置する。
    """
    if quant and offload_mode == "model_cpu" and _shared["loaded"]:
        print(
            "[pipeline_manager] warning: QWENIMG_QUANT(GGUF)とQWENIMG_OFFLOAD=model_cpuの組み合わせは"
            "未サポートです。共有コンポーネントを強制的にGPU常駐にします。"
        )
        if _shared["vae"] is not None:
            _shared["vae"].to("cuda")
        if _shared["text_encoder"] is not None:
            _shared["text_encoder"].to("cuda")


def _fuse_lightning_lora_and_cast_to_fp8(
    transformer,
    lora_local_path: str,
    lora_hf_repo: str,
    lora_hf_file: str,
) -> None:
    """Lightning 4steps LoRA を transformer の重みに fuse(焼き込み)し、
    その後 enable_layerwise_casting でストレージのみ fp8_e4m3fn に圧縮する。

    実機検証済みの手順(RTX PRO 6000 Blackwell, bf16 2511 transformer基準):
      1. bf16 transformer ロード直後: 約38GB
      2. Lightning LoRA を transformer.load_lora_adapter() でロード
         (LoRAファイルは ComfyUI/Musubi 形式のキー名(lora_down/lora_up/alpha)なので、
         diffusers の _convert_non_diffusers_qwen_lora_to_diffusers() で PEFT形式に変換してから渡す。
         変換後のキーには "transformer." プレフィックスが付くため
         load_lora_adapter(..., prefix="transformer")(デフォルト値)を使うこと)。
      3. fuse_lora() で重みに焼き込み → unload_lora() + empty_cache()
      4. enable_layerwise_casting(storage_dtype=fp8_e4m3fn, compute_dtype=bfloat16) + empty_cache():
         約19GB(ほぼ瞬時にストレージがfp8化される)

    fuse後はLoRAを無効化できない(重みに永続的に焼き込まれる)ため、
    quant="fp8-lightning" は常にLightning適用状態になる(set_edit_lightning() は常にTrue)。
    """
    lora_path = _resolve_model_path(lora_local_path, lora_hf_repo, lora_hf_file)
    raw_sd = {}
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        for key in f.keys():
            raw_sd[key] = f.get_tensor(key)
    converted_sd = _convert_non_diffusers_qwen_lora_to_diffusers(raw_sd)

    transformer.load_lora_adapter(converted_sd, adapter_name="lightning_fuse", prefix="transformer")
    transformer.fuse_lora(adapter_names=["lightning_fuse"])
    transformer.unload_lora()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_edit_group_locked():
    """Edit transformer をロードし、QwenImageEditPlusPipeline を構築する(共有コンポーネントを再利用)。

    ロード順序に注意: 大きい transformer(bf16で約40GB)は「まず自分だけでVRAMに載せる」ことを
    優先し、共有コンポーネント(text_encoder等)のロードはその後に回す。fp8-lightning は特に
    この順序が重要(fuse時点では圧縮前のbf16、約38GBを一時的に必要とする)。
    """
    if _edit_group["loaded"]:
        return
    raw_quant = _get_runtime_config().quant
    quant = quant_suffix(raw_quant)
    fp8_lightning = is_fp8_lightning_quant(raw_quant)
    small_transformer = bool(quant) or fp8_lightning
    t0 = time.time()
    offload_mode = _get_offload_mode(small_transformer_active=small_transformer)
    load_device = _t2i_load_device(offload_mode)

    fallback_used = False
    # nf4 TE の一時ピーク回避(24GB級カード対応、単一GPUに全ウェイト常駐させるため): bnb nf4 は
    # bf16 で materialize してから量子化するため一時ピーク約13.8GBが発生する。GGUF/fp8-lightning の
    # transformer を先にGPUへ載せているとこのピークが上乗せされ24GB級カードでOOMするため、nf4 の
    # ときだけ共有コンポーネント(nf4 TE)を transformer より先にロードする(量子化後の常駐は約5.5GB
    # なので、後から GGUF transformer 約12GB を載せても合計約18GBで24GBに収まる)。
    if small_transformer and _get_runtime_config().te_quant == "nf4" and not _shared["loaded"]:
        print("[pipeline_manager] nf4 TE: 共有text_encoderをtransformerより先にロードします(一時ピーク回避)")
        _load_shared_components_locked(small_transformer_active=small_transformer)

    if quant:
        filename = EDIT_GGUF_FILENAME_TEMPLATE.format(suffix=quant)
        local_path = os.path.join(COMFYUI_MODELS_DIR, "diffusion_models", filename)
        path = _resolve_model_path(local_path, EDIT_GGUF_HF_REPO, filename)
        print(f"[pipeline_manager] loading Edit transformer as GGUF({quant}) from {path}")
        transformer = _load_transformer_gguf(path, EDIT_GGUF_CONFIG_REPO)
        # diffusers-server の現行2511実装と同じく、GGUFLinearへは pipeline-level
        # load_lora_weights() ではなく transformer-level API で適用する。
        # GPUへ移動する前のCPU上で行うこと。
        _apply_gguf_edit_lora(transformer)
        # GGUFは小さいためCPU RAM常駐を避け、常にフルGPU常駐にする(group系オフロードは使わない)。
        transformer.to("cuda")
        transformer_offload_mode = "none"
    elif fp8_lightning:
        # bf16 2511 transformerを直接GPUへロード(約38GB)し、その場でLightning LoRAをfuseしてから
        # enable_layerwise_casting でストレージをfp8化する(約19GB)。offload_modeに関わらず
        # 常に直接 "cuda:0" へロードする(group系オフロードは使わない)。
        path = _resolve_model_path(EDIT_TRANSFORMER_PATH, EDIT_TRANSFORMER_HF_REPO, EDIT_TRANSFORMER_HF_FILE)
        print(f"[pipeline_manager] loading Edit transformer for fp8-lightning fuse from {path} (直接cuda:0へ)")
        transformer = _load_transformer_from_config(EDIT_PROCESSOR_REPO, "transformer", path, "cuda:0")
        print("[pipeline_manager] fusing Lightning LoRA and casting to fp8_e4m3fn storage...")
        _fuse_lightning_lora_and_cast_to_fp8(
            transformer, EDIT_LORA_LIGHTNING_PATH, EDIT_LORA_LIGHTNING_HF_REPO, EDIT_LORA_LIGHTNING_HF_FILE
        )
        if torch.cuda.is_available():
            print(f"[pipeline_manager] fp8-lightning transformer ready, VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB")
        transformer_offload_mode = "none"
    else:
        try:
            path = _resolve_model_path(EDIT_TRANSFORMER_PATH, EDIT_TRANSFORMER_HF_REPO, EDIT_TRANSFORMER_HF_FILE)
            print(f"[pipeline_manager] loading Edit transformer from {path} (load_device={load_device})")
            transformer = _load_transformer_from_config(
                EDIT_PROCESSOR_REPO, "transformer", path, load_device
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[pipeline_manager] primary Edit transformer failed ({exc!r}); falling back to 2509 fp8")
            fallback_used = True
            path = _resolve_model_path(
                EDIT_TRANSFORMER_FALLBACK_PATH, EDIT_TRANSFORMER_FALLBACK_HF_REPO, EDIT_TRANSFORMER_FALLBACK_HF_FILE
            )
            transformer = _load_transformer_from_config(
                EDIT_PROCESSOR_REPO, "transformer", path, load_device, strip_prefix=EDIT_TRANSFORMER_FALLBACK_PREFIX
            )
        transformer_offload_mode = offload_mode

    # transformer をVRAMに確保した後で共有コンポーネント(text_encoder等)をロードする。
    _load_shared_components_locked(small_transformer_active=small_transformer)
    _warn_if_model_cpu_with_quant(quant or ("fp8-lightning" if fp8_lightning else None), offload_mode)

    proc_dir = snapshot_download(repo_id=EDIT_PROCESSOR_REPO, allow_patterns=["processor/*"])
    # 注意: AutoProcessor.from_pretrained() はこの環境(transformers 5.1.0)だと
    # preprocessor_config.json 内の "processor_class": "Qwen2VLProcessor" を正しく解決できず、
    # 画像処理を持たない素の Qwen2Tokenizer にフォールバックしてしまう(生成時に "pixel_values"
    # KeyError で落ちる)。Qwen2VLProcessor を明示指定する。
    processor = Qwen2VLProcessor.from_pretrained(proc_dir, subfolder="processor")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE_REPO, subfolder="scheduler")

    if transformer_offload_mode == "model_cpu":
        edit_pipe = QwenImageEditPlusPipeline(
            scheduler=scheduler,
            vae=_shared["vae"],
            text_encoder=_shared["text_encoder"],
            tokenizer=_shared["tokenizer"],
            processor=processor,
            transformer=transformer,
        )
        edit_pipe.enable_model_cpu_offload()
    else:
        if not quant and not fp8_lightning:  # quant/fp8_lightning時は上ですでに .to("cuda") 済み
            configure_transformer_offload(transformer, transformer_offload_mode)
        edit_pipe = QwenImageEditPlusPipeline(
            scheduler=scheduler,
            vae=_shared["vae"],
            text_encoder=_shared["text_encoder"],
            tokenizer=_shared["tokenizer"],
            processor=processor,
            transformer=transformer,
        )

    apply_attention_backend(transformer, _get_runtime_config().attention_backend, _get_runtime_config().device)
    apply_compile(transformer, _get_runtime_config().compile)

    quant_label = "fp8-lightning" if fp8_lightning else quant
    if fp8_lightning:
        # Lightning LoRAはすでに重みにfuse済み。追加のLoRAロードは不要で常に適用状態(無効化不可)。
        _edit_group["lora_available"] = True
        _edit_group["lightning_merged"] = True
    elif quant:
        # GGUF LoRA は transformer-level でロード・初期無効化済み。
        if _edit_group.get("lora_available"):
            try:
                edit_pipe.disable_lora()
            except Exception as e:  # noqa: BLE001
                print(f"[pipeline_manager] warning: GGUF Edit LoRA の初期無効化に失敗しました: {e}")
    else:
        _apply_edit_loras(edit_pipe, gguf_quantized=False)

    _edit_group["transformer"] = transformer
    _edit_group["edit_pipe"] = edit_pipe
    _edit_group["scheduler"] = scheduler
    _edit_group["processor"] = processor
    _edit_group["loaded"] = True
    _edit_group["load_time_s"] = time.time() - t0
    _edit_group["fallback"] = fallback_used
    _edit_group["quant"] = quant_label
    print(
        f"[pipeline_manager] Edit group loaded in {_edit_group['load_time_s']:.1f}s "
        f"(offload_mode={transformer_offload_mode}, fallback={fallback_used}, quant={quant_label})"
    )


def _apply_edit_loras(pipe, gguf_quantized: bool = False) -> None:
    """非GGUF Edit用Lightning LoRAをpipeline-level APIでロードする。

    GGUFは `_apply_gguf_edit_lora()` のtransformer-level経路を使う。引数は旧呼び出しとの
    互換性のため残している。
    """
    try:
        path = _resolve_model_path(EDIT_LORA_LIGHTNING_PATH, EDIT_LORA_LIGHTNING_HF_REPO, EDIT_LORA_LIGHTNING_HF_FILE)
        pipe.load_lora_weights(path, adapter_name="lightning")
        pipe.disable_lora()  # 既定は無効
        _edit_group["lora_available"] = True
    except Exception as e:  # noqa: BLE001
        _edit_group["lora_available"] = False
        _edit_group["lora_unavailable_reason"] = f"{type(e).__name__}: {e}"[:300]
        if gguf_quantized:
            print(
                f"[pipeline_manager] warning: GGUF量子化transformerへのEdit Lightning LoRA適用に失敗しました"
                f"(既知の制約: PEFTがGGUFLinearを未対応)。LoRAなしにフォールバックします: "
                f"{type(e).__name__}: {e}"
            )
        else:
            print(f"[pipeline_manager] warning: Edit Lightning LoRA のロードに失敗しました: {e}")


def _apply_gguf_edit_lora(transformer) -> None:
    """GGUF Edit transformerへLightning LoRAをCPU上で直接適用する。

    diffusers-serverの現行2511実装と同じ経路。pipeline-level APIはGGUFLinearの
    ターゲット検出に失敗するが、transformer-level load_lora_adapter()は対応する。
    """
    try:
        path = _resolve_model_path(
            EDIT_LORA_LIGHTNING_PATH,
            EDIT_LORA_LIGHTNING_HF_REPO,
            EDIT_LORA_LIGHTNING_HF_FILE,
        )
        raw_sd = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                raw_sd[key] = f.get_tensor(key)
        converted_sd = _convert_non_diffusers_qwen_lora_to_diffusers(raw_sd)
        transformer.load_lora_adapter(converted_sd, adapter_name="lightning", prefix="transformer")
        transformer.disable_lora()
        _edit_group["lora_available"] = True
        _edit_group["lora_unavailable_reason"] = None
        print("[pipeline_manager] GGUF Edit transformer: Lightning LoRA applied (transformer-level adapter)")
    except Exception as e:  # noqa: BLE001
        _edit_group["lora_available"] = False
        _edit_group["lora_unavailable_reason"] = f"{type(e).__name__}: {e}"[:300]
        print(
            "[pipeline_manager] warning: GGUF Edit transformer への Lightning LoRA適用に失敗しました。"
            "LoRAなしにフォールバックします(steps/cfgを通常品質側に自動調整): "
            f"{type(e).__name__}: {e}"
        )


def set_edit_lightning(pipe, enabled: bool) -> bool:
    """LoRA未ロード/適用失敗の場合は常に False を返す(要求されても無効のまま)。
    fp8-lightning(重みにfuse済み)の場合は常に True を返す(無効化不可)。
    """
    if _edit_group.get("lightning_merged"):
        return True
    if not _edit_group.get("lora_available"):
        return False
    try:
        if enabled:
            # disable_lora() が立てるPEFTの無効化フラグは set_adapters() だけでは
            # 解除されない。先に明示的に有効化しないとLightningがno-opになる。
            pipe.enable_lora()
            pipe.set_adapters(["lightning"], adapter_weights=[1.0])
        else:
            pipe.disable_lora()
        return enabled
    except Exception as e:  # noqa: BLE001
        print(f"[pipeline_manager] warning: Edit Lightning LoRA 切替に失敗しました: {e}")
        return False


def set_scheduler_shift(scheduler, shift) -> None:
    """scheduler の shift(dynamic shifting用)を上書きする。None なら何もしない。"""
    if shift is None:
        return
    shift = float(shift)
    if scheduler.config.get("use_dynamic_shifting", False):
        # dynamic shiftingでは config["shift"] は使われず、解像度から算出したmuが
        # 使用される。base/maxを同値にして実効shiftを一定値へ固定する。
        log_shift = math.log(shift)
        scheduler.config["base_shift"] = log_shift
        scheduler.config["max_shift"] = log_shift
    else:
        scheduler.config["shift"] = shift


# ============================================================================
# パイプライン取得
# ============================================================================
def get_edit_pipeline() -> QwenImageEditPlusPipeline:
    if not _edit_group["loaded"]:
        with _lock:
            if not _edit_group["loaded"]:
                _load_edit_group_locked()
    return _edit_group["edit_pipe"]


def get_edit_i2i_pipeline() -> QwenImageImg2ImgPipeline:
    """Edit(2511)transformer を参照共有した QwenImageImg2ImgPipeline を返す(Edit-I2I)。

    vae/text_encoder/tokenizer/transformer はすべて edit_pipe と同一インスタンスを参照する
    だけで、コピーは一切行わない(追加 VRAM ゼロ)。scheduler だけは
    FlowMatchEulerDiscreteScheduler.from_config(...) で独立インスタンスにする
    (QwenImageEditPlusPipeline と set_timesteps() 状態を奪い合わないため)。

    `_edit_group["i2i_pipe"]` にキャッシュする。unload("edit") は edit_pipe と併せて
    i2i_pipe も必ず解放する(transformer への参照が残ると VRAM が解放されない)。
    """
    edit_pipe = get_edit_pipeline()  # Editグループのロードを確定させる(冪等)
    cached = _edit_group.get("i2i_pipe")
    if cached is not None:
        return cached
    with _lock:
        cached = _edit_group.get("i2i_pipe")
        if cached is not None:
            return cached
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(edit_pipe.scheduler.config)
        i2i_pipe = QwenImageImg2ImgPipeline(
            scheduler=scheduler,
            vae=edit_pipe.vae,
            text_encoder=edit_pipe.text_encoder,
            tokenizer=edit_pipe.tokenizer,
            transformer=edit_pipe.transformer,
        )
        _edit_group["i2i_pipe"] = i2i_pipe
    return i2i_pipe


# ============================================================================
# 解放 / ステータス
# ============================================================================
def unload(target: str = "all") -> dict:
    """VRAM 解放。target: "edit"(Editグループ) / "all"(共有含め全て)。"""
    import gc

    freed = []
    with _lock:
        if target in ("edit", "all") and _edit_group["loaded"]:
            _edit_group["transformer"] = None
            _edit_group["edit_pipe"] = None
            # i2i_pipe は transformer を参照共有しているため必ず一緒に解放する
            # (残すと transformer への参照が残り VRAM が解放されない)。
            _edit_group["i2i_pipe"] = None
            _edit_group["text_only_call"] = None
            _edit_group["scheduler"] = None
            _edit_group["processor"] = None
            _edit_group["loaded"] = False
            _edit_group["quant"] = None
            _edit_group["lora_available"] = None
            _edit_group["lora_unavailable_reason"] = None
            _edit_group["lightning_merged"] = False
            freed.append("edit")
        if target == "all" and _shared["loaded"] and not _edit_group["loaded"]:
            _shared["vae"] = None
            _shared["text_encoder"] = None
            _shared["tokenizer"] = None
            _shared["loaded"] = False
            freed.append("shared")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    print(f"[pipeline_manager] unloaded: {freed}")
    return {"freed": freed}


def get_status() -> dict:
    vram = None
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        vram = {
            "allocated_gb": torch.cuda.memory_allocated() / (1024 ** 3),
            "max_allocated_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
            "free_gb": free_bytes / (1024 ** 3),
            "total_gb": total_bytes / (1024 ** 3),
        }
    return {
        "offload_mode": _offload_mode,
        "runtime_config": repr(_get_runtime_config()),
        "gpu_busy": generation_lock.locked(),
        "vram": vram,
        "shared_loaded": _shared["loaded"],
        "shared_load_time_s": _shared["load_time_s"],
        "te_quant_effective": _shared["te_quant_effective"],
        "edit_loaded": _edit_group["loaded"],
        "edit_load_time_s": _edit_group["load_time_s"],
        "edit_transformer_fallback": _edit_group["fallback"],
        "edit_quant": _edit_group["quant"],
        "edit_lora_available": _edit_group["lora_available"],
        "edit_lora_unavailable_reason": _edit_group["lora_unavailable_reason"],
        "edit_lightning_merged": _edit_group["lightning_merged"],
    }
