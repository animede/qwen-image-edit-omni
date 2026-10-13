# Qwen-Image-Edit-2511 Omni Server

[English](README.en.md) | 日本語

1つの `Qwen-Image-Edit-2511` transformerを、画像編集だけでなくテキスト画像生成（T2I）と
画像画像変換（I2I）にも流用する、自己完結型のFastAPIサーバーです。ブラウザUIは日本語・英語を
切り替えられます。

このリポジトリはEditモデル1つで次の3モードを提供します。無印`Qwen-Image`や
`Qwen-Image-2512`などのT2I専用transformerはロードしません。

| 入力 | モード | 実装 |
|---|---|---|
| 参照画像なし | T2I | `QwenImageEditPlusPipeline`を`image=None`で実行 |
| 参照画像1〜3枚、`strength`なし | Edit | 通常のPlus画像条件付け |
| 参照画像1枚、`0 < strength <= 1` | I2I | 共有部品で構築した`QwenImageImg2ImgPipeline` |

## サンプルUI

![Qwen-Image-Edit-2511 Omni ServerのサンプルUI](docs/images/ui-sample.png)

詳しい原理、制約、実装上の落とし穴は
[EditモデルをT2I/I2Iへ流用する技術](docs/edit2511-multirole-techniques.md)を参照してください。

## 特長

- 1つのEdit-2511 transformerでT2I / Edit / I2Iを実行
- bf16、GGUF、fp8-lightningを選択可能
- transformer / VAE / text encoder / tokenizerをモード間で共有
- GGUF transformerへLightning LoRAを直接適用
- GPU生成を同時1件に制限し、競合時はHTTP 409を返却
- 遅延ロードと明示的なVRAM解放API
- ダークテーマのレスポンシブUI（日本語 / English）

## 必要環境

- CUDA対応GPU
- Python 3.12
- PyTorch、Transformers、Accelerate、PEFT、Safetensors、Hugging Face Hub
- git main版Diffusers

既存のComfyUI用Python環境を継承するvenvを作る場合の例です。

```bash
/path/to/comfy-env/bin/python3 -m venv --system-site-packages venv
echo "/path/to/comfy-env/lib/python3.12/site-packages" \
  > venv/lib/python3.12/site-packages/comfy_env.pth

venv/bin/pip install fastapi "uvicorn[standard]" python-multipart
venv/bin/pip install \
  "git+https://github.com/huggingface/diffusers"
```

git main版Diffusersが必要なのは、Editパイプラインの内部プロンプト処理が`image=None`を扱える
実装に依存するためです。Diffusers本体は変更せず、[edit_text_only.py](edit_text_only.py)で
呼び出し口だけを実行時に調整します。

## 起動

推奨構成（GGUF Q4_K_M）:

```bash
cd /path/to/qwen-image-edit-omni
QWENIMG_QUANT=gguf-q4_k_m \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8602
```

ブラウザで`http://localhost:8602/`を開きます。モデルは起動時ではなく、最初の生成要求時に
ロードされます。重みがComfyUI配下にない場合はHugging Face Hubから取得します。

## UIでのモード選択

- T2I: 参照画像を選ばず、プロンプトを入力
- Edit: 参照画像を1〜3枚選び、`strength`は空欄
- I2I: 参照画像を1枚選び、`strength`を指定

Lightning有効時は通常`steps=4`、`cfg=1.0`、`shift=3.0`が使われます。CFGが1.0のため、
ネガティブプロンプトは実質的に作用しません。

## 環境変数

| 変数 | 既定値 | 説明 |
|---|---:|---|
| `QWENIMG_QUANT` | `none` | `none`（bf16）、`gguf-q4_k_m`など、`fp8-lightning` |
| `QWENIMG_TE_QUANT` | `none` | text encoderを`none`（bf16）または`nf4`でロード |
| `QWENIMG_OFFLOAD` | `auto` | `none` / `group` / `group_lowvram` / `model_cpu` |
| `QWENIMG_ATTN` | `default` | attention backend（`native` / `flex` / `xformers`など） |
| `QWENIMG_COMPILE` | `0` | `1`で`torch.compile`を有効化 |
| `QWENIMG_DEVICE` | `cuda` | 実行デバイス |
| `COMFYUI_DIR` | `~/ComfyUI` | ローカル重みを優先検索するComfyUIディレクトリ |

### 量子化とLightning

- GGUF: VRAM効率を優先。Lightning LoRAはCPU上でtransformerへ直接ロードしてからGPUへ移動します。
- fp8-lightning: bf16 transformerへLoRAをfuseし、fp8ストレージへ変換します。Lightningは無効化できません。
- bf16: 最大のメモリを使いますが、通常のpipeline-level LoRA切り替えが可能です。
- LoRA適用に失敗した場合、少ステップのまま実行せず、自動的に`30 steps / cfg 4.0`側へ戻します。

`QWENIMG_TE_QUANT=nf4`はtext encoderを約5.5GBまで圧縮します。GGUFと組み合わせる場合は、
NF4変換時の一時ピークを避けるためtext encoderを先にロードします。

## API

### `POST /api/edit`

`multipart/form-data`を受け取ります。

| フィールド | 型 | 既定値 | 説明 |
|---|---|---:|---|
| `images` | file[] | なし | 0枚=T2I、1〜3枚=Edit、1枚+strength=I2I |
| `prompt` | string | 必須 | 生成または編集指示 |
| `negative_prompt` | string | `""` | ネガティブプロンプト |
| `steps` | integer | `4` | 推論ステップ数 |
| `cfg` | number | `1.0` | `true_cfg_scale` |
| `seed` | integer | `-1` | `-1`でランダム |
| `lightning` | boolean | `true` | Lightning 4-step LoRA |
| `shift` | number | 自動 | scheduler shift |
| `strength` | number | なし | I2I強度。`0 < strength <= 1`、画像1枚必須 |
| `width` / `height` | integer | 自動 | 16の倍数へ丸められる出力寸法 |

例（T2I）:

```bash
curl -X POST http://localhost:8602/api/edit \
  -F 'prompt=A cinematic photograph of a red apple on a wooden table' \
  -F 'steps=4' -F 'cfg=1.0' -F 'lightning=true' \
  -F 'width=1024' -F 'height=1024'
```

レスポンスには`image_url`、実効パラメータ、生成時間、ピークVRAM、判定されたサブモードが
含まれます。

### `GET /api/status`

モデルのロード状態、量子化、offload、VRAM、直近生成の概要を返します。

### `POST /api/unload`

```json
{"target": "edit"}
```

`target`は`edit`または`all`です。I2Iパイプラインも同じtransformerを参照するため、Editと一緒に
参照を破棄します。

## ファイル構成

```text
qwen-image-edit-omni/
├── app.py
├── pipeline_manager.py
├── edit_text_only.py
├── static/
├── tests/
├── docs/
│   ├── edit2511-multirole-techniques.md
│   └── edit2511-multirole-techniques.en.md
├── outputs/
├── requirements.txt
├── README.md
└── README.en.md
```

## 検証状況と注意

- RTX PRO 6000 BlackwellでGGUF Q4_K_MのT2I / Edit / I2Iを実機確認済みです。
- 生成品質にはモデル、量子化、LoRA、shift、解像度、プロンプトが影響します。
- `edit_text_only.py`はDiffusersの関数ソース内の既知の2箇所を置換します。将来Diffusers側の
  実装が変わり置換点が見つからない場合、T2Iだけを明示的なエラーにし、通常Editは維持します。
- 本プロジェクトは評価・研究用途の最小サーバーです。認証、レート制限、永続ジョブキューは
  含みません。

## 技術資料

- [EditモデルをT2I/I2Iへ流用する技術（日本語）](docs/edit2511-multirole-techniques.md)
- [Reusing an Edit model for T2I and I2I (English)](docs/edit2511-multirole-techniques.en.md)

## ライセンス

本リポジトリのソースコードの著作権者: © 2026 YUZUKI (animede)。著作権表示と [NOTICE](NOTICE) の内容は、Apache-2.0 第4条に基づき再配布時も保持してください。

このプロジェクトは[Apache License 2.0](LICENSE)で提供されます。利用するモデル、モデル重み、
依存ライブラリには、それぞれの提供元が定める別のライセンスが適用される場合があります。
