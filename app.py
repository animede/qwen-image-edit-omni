# -*- coding: utf-8 -*-
"""
Qwen-Image-Edit-2511 統合サーバ(Edit モデル1つで Edit / T2I / I2I)。

1つの `/api/edit` エンドポイントが参照画像の枚数・strength の有無で3モードに振り分ける:
  - 参照画像 1〜3枚(strength なし) : 通常の Edit(Plus 条件付け)
  - 参照画像 0枚                    : テキストのみ生成(T2I)
  - 参照画像 1枚 + strength(0<s<=1) : Edit transformer を共有した I2I

GPU 処理は同時1件に排他(pipeline_manager.generation_lock、busy時 409)。
生成画像は outputs/ に保存し、メタデータ(所要時間・ピークVRAM・使用パラメータ)と共に返す。
"""
import io
import os
import time
import traceback
import uuid
from datetime import datetime
from typing import List, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

import edit_text_only
import pipeline_manager as pm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

app = FastAPI(title="Qwen-Image-Edit-2511 統合サーバ(Edit/T2I/I2I)")

_last_generation = {"mode": None, "elapsed_s": None, "peak_vram_gb": None, "at": None}

MAX_EDIT_IMAGES = 3


def _round16(x: int) -> int:
    return max(16, round(x / 16) * 16)


def _new_output_path(mode: str, ext: str = "png") -> tuple:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{mode}_{ts}_{uuid.uuid4().hex[:8]}.{ext}"
    path = os.path.join(OUTPUTS_DIR, name)
    return path, name


def _preprocess_image(image: Image.Image, target_pixels: int = 1024 * 1024) -> Image.Image:
    """ComfyUI の ImageScaleToTotalPixels 相当。アスペクト比維持で総画素数を揃え、16の倍数に丸める。"""
    image = image.convert("RGB")
    w, h = image.size
    if w <= 0 or h <= 0:
        raise ValueError("invalid image size")
    scale = (target_pixels / (w * h)) ** 0.5
    new_w = _round16(w * scale)
    new_h = _round16(h * scale)
    if (new_w, new_h) != (w, h):
        image = image.resize((new_w, new_h), Image.LANCZOS)
    return image


def _make_generator(seed: Optional[int]):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if seed is None or seed < 0:
        return None, None
    return torch.Generator(device=device).manual_seed(seed), seed


def _acquire_gpu_or_409():
    if not pm.generation_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409, detail="別の生成が実行中です。しばらく待ってから再試行してください。"
        )


class UnloadRequest(BaseModel):
    target: str = "all"


@app.post("/api/edit")
async def generate_edit(
    images: List[UploadFile] = File(None),
    prompt: str = Form(...),
    negative_prompt: str = Form(pm.NEGATIVE_PROMPT_DEFAULT),
    steps: int = Form(4),
    cfg: float = Form(1.0),
    seed: int = Form(-1),
    lightning: bool = Form(True),
    shift: Optional[float] = Form(None),
    strength: Optional[float] = Form(None),
    width: Optional[int] = Form(None),
    height: Optional[int] = Form(None),
):
    """Edit-2511 transformer 1つで Edit / T2I / I2I をすべて賄う。

    - 参照画像 1〜3枚(strength なし) : 通常の Edit(Plus 条件付け)。
    - 参照画像 0枚                    : テキストのみ生成(T2I)。edit_text_only の
      ランタイムパッチ済み __call__(image=None)を使う。
    - 参照画像 1枚 + strength(0<s<=1) : Edit transformer を共有した I2I。
    """
    images = images or []
    if strength is not None and not (0 < strength <= 1):
        raise HTTPException(status_code=400, detail="strength は 0 より大きく 1 以下で指定してください。")
    if strength is not None and len(images) != 1:
        raise HTTPException(status_code=400, detail="strength 指定時(Edit-I2I)は参照画像をちょうど1枚アップロードしてください。")
    if len(images) > MAX_EDIT_IMAGES:
        raise HTTPException(status_code=400, detail=f"参照画像は最大{MAX_EDIT_IMAGES}枚までです。")

    src_images = []
    for f in images:
        contents = await f.read()
        try:
            img = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"画像の読み込みに失敗しました: {exc}")
        src_images.append(_preprocess_image(img))

    edit_i2i = strength is not None
    text_only = not src_images
    out_w = _round16(width) if width else None
    out_h = _round16(height) if height else None

    _acquire_gpu_or_409()
    try:
        if edit_i2i:
            pipe = pm.get_edit_i2i_pipeline()
        else:
            pipe = pm.get_edit_pipeline()

        steps_eff = steps
        cfg_eff = cfg
        shift_eff = shift
        lightning_active = pm.set_edit_lightning(pipe, lightning)
        lightning_unavailable = lightning and not lightning_active
        # fp8-lightning(重みにfuse済み)は lightning_active が常にTrueになるが、
        # 推奨パラメータの強制適用はユーザーが実際に lightning=true を要求した場合のみ行う。
        if lightning and lightning_active:
            if steps_eff <= 0 or steps_eff > 12:
                steps_eff = 4
            cfg_eff = pm.LIGHTNING_TRUE_CFG_SCALE
            shift_eff = shift if shift is not None else pm.LIGHTNING_SHIFT
        elif lightning_unavailable:
            # LoRAが未ロードまたは適用失敗。lightning向けの少stepsのままだと
            # 品質が大きく落ちるため、通常品質側のパラメータにフォールバックする。
            if steps_eff <= 8:
                steps_eff = 30
            if cfg_eff <= 1.5:
                cfg_eff = 4.0

        pm.set_scheduler_shift(pipe.scheduler, shift_eff)

        generator, used_seed = _make_generator(seed)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        if edit_i2i:
            # Edit transformer を共有した I2I。img2img は単体画像を image= で受ける。
            result = pipe(
                image=src_images[0],
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                strength=strength,
                num_inference_steps=steps_eff,
                true_cfg_scale=cfg_eff,
                width=out_w,
                height=out_h,
                generator=generator,
            )
        elif text_only:
            # 参照画像なし(テキストのみ生成 = T2I)。ランタイムパッチ済み __call__(image=None)。
            patched_call = edit_text_only.get_text_only_edit_call()
            result = patched_call(
                pipe,
                image=None,
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                num_inference_steps=steps_eff,
                true_cfg_scale=cfg_eff,
                width=out_w,
                height=out_h,
                generator=generator,
            )
        else:
            # 重要: QwenImageEditPlusPipeline には必ずリスト(image=[img, ...])で渡すこと。
            # 単体画像で渡すと Plus 条件付けが効かずキャラクター同一性が崩れる。
            result = pipe(
                image=src_images,
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                num_inference_steps=steps_eff,
                true_cfg_scale=cfg_eff,
                generator=generator,
            )
        elapsed = time.time() - t0
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else None

        out_image = result.images[0]
        out_name_mode = "edit_i2i" if edit_i2i else ("t2i" if text_only else "edit")
        out_path, out_name = _new_output_path(out_name_mode)
        out_image.save(out_path)

        meta = {
            "mode": "edit",
            "edit_i2i": edit_i2i,
            "text_to_image": text_only,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "steps": steps_eff,
            "cfg": cfg_eff,
            "shift": shift_eff,
            "strength": strength,
            "width": out_w,
            "height": out_h,
            "seed": used_seed,
            "lightning": lightning_active,
            "elapsed_s": elapsed,
            "peak_vram_gb": peak_vram_gb,
            "image_url": f"/outputs/{out_name}",
            "num_reference_images": len(src_images),
            "edit_transformer_fallback": pm._edit_group["fallback"],
            "quant": pm._edit_group["quant"],
            "lightning_requested": lightning,
            "lightning_unavailable_reason": (
                pm._edit_group.get("lora_unavailable_reason")
                or "Lightning LoRAを利用できないためフォールバックしました(steps/cfgを通常品質側に自動調整)"
                if lightning_unavailable else None
            ),
        }
        _last_generation.update(mode="edit", elapsed_s=elapsed, peak_vram_gb=peak_vram_gb, at=datetime.now().isoformat())
        return meta
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"生成に失敗しました: {exc}")
    finally:
        pm.generation_lock.release()


@app.post("/api/unload")
def unload(req: UnloadRequest):
    if req.target not in ("edit", "all"):
        raise HTTPException(status_code=400, detail="target は edit / all のいずれかです")
    return pm.unload(req.target)


@app.get("/api/status")
def status():
    st = pm.get_status()
    st["last_generation"] = _last_generation
    return st


# --- 生成画像・静的ファイル配信 ---
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))
