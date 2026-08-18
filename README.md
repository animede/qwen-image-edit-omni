# Qwen-Image-Edit-2511 統合サーバ(Edit / T2I / I2I)

**1つの Qwen-Image-Edit-2511 transformer(GGUF / fp8-lightning / bf16)で、Edit だけでなく
T2I(テキストから画像生成)と I2I(画像から画像生成)もすべて生成できる**評価用 FastAPI
サーバと、そのブラウザUIです。

`Ｑwenimage-edit-diffusers` で開発・実機検証した「Edit モデル1つで3モードを賄う」機能だけを
抽出した、自己完結の最小リポジトリです。T2I/I2I 専用モデル(無印 Qwen-Image・2512)、
ControlNet、Inpaint、Layered は含みません。

## 仕組み

`/api/edit` エンドポイントが参照画像の枚数と `strength` の有無で3モードに自動振り分けします。

| 入力 | モード | 実現方法 |
|---|---|---|
| 参照画像 1〜3枚(strength なし) | **Edit** | `QwenImageEditPlusPipeline`(Plus 条件付け) |
| 参照画像 0枚 | **T2I** | `QwenImageEditPlusPipeline.__call__` を `image=None` 対応にランタイムパッチ([edit_text_only.py](edit_text_only.py)) |
| 参照画像 1枚 + `strength`(0<s≤1) | **I2I** | Edit の transformer/vae/text_encoder/tokenizer を参照共有した `QwenImageImg2ImgPipeline`(追加VRAMゼロ) |

vae / text_encoder / tokenizer / scheduler は `Qwen/Qwen-Image` 由来を共有します。

## 構成

```
qwen-image-edit-omni/
├── venv/                  # --system-site-packages + comfy_env.pth で comfy-env を継承
├── pipeline_manager.py    # Edit グループのロード(bf16/GGUF/fp8-lightning)・共有コンポーネント・パイプライン取得
├── edit_text_only.py      # 参照画像なし(T2I)用の QwenImageEditPlusPipeline.__call__ ランタイムパッチ
├── app.py                 # FastAPI 本体(ポート8602)
├── static/                # 評価UI(index.html / app.js / style.css)
├── outputs/               # 生成画像の保存先(git管理外)
├── requirements.txt
└── README.md
```

## セットアップ

venv は comfy-env(稼働中の ComfyUI と共有)のパッケージを継承する構成です。

```bash
/home/animede/comfy-env/bin/python3 -m venv --system-site-packages \
  /home/animede/qwen-image-edit-omni/venv
echo "/home/animede/comfy-env/lib/python3.12/site-packages" \
  > /home/animede/qwen-image-edit-omni/venv/lib/python3.12/site-packages/comfy_env.pth
```

torch / transformers / accelerate / peft / safetensors / huggingface_hub は
comfy-env のものを使います(comfy-env には直接 `pip install` しないでください)。
fastapi / uvicorn / python-multipart / pydantic / Pillow が不足していた場合のみ:

```bash
/home/animede/qwen-image-edit-omni/venv/bin/pip install fastapi "uvicorn[standard]" python-multipart
```

**diffusers は git main 版が必須**です。参照画像なし T2I(`edit_text_only.py` のパッチ)は
`QwenImageEditPlusPipeline._get_qwen_prompt_embeds` が `image=None` を扱えることに依存し、
comfy-env のリリース版 0.36.0 では `pixel_values` の `KeyError` で失敗します。git main 版は
これに対応済みです。この venv だけに git 版をインストールしてください(comfy-env 側は
0.36.0 のまま変更されず、稼働中の ComfyUI には影響しません):

```bash
/home/animede/qwen-image-edit-omni/venv/bin/pip install "git+https://github.com/huggingface/diffusers"
```

## 起動

```bash
# GGUF Q4_K_M(VRAM 約12〜13GB、この環境の推奨)
QWENIMG_QUANT=gguf-q4_k_m PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/animede/qwen-image-edit-omni/venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8602
```

ブラウザで `http://<ホスト>:8602/` を開くと評価UIが表示されます。モデルは起動時ではなく
初回生成リクエスト時に遅延ロードされます。

## 環境変数

| 変数 | 既定 | 説明 |
|---|---|---|
| `QWENIMG_QUANT` | `none` | `none`(bf16)/ `gguf-q4_k_m` など(unsloth配布のGGUFサフィックス)/ `fp8-lightning`(bf16にLightning 4steps LoRAをfuseしてfp8圧縮) |
| `QWENIMG_TE_QUANT` | `none` | `none`(bf16 text_encoder 約16GB)/ `nf4`(bnb 4bit 約5.5GB。transformer と独立に指定可) |
| `QWENIMG_OFFLOAD` | `auto` | `none` / `group` / `group_lowvram` / `model_cpu` |
| `QWENIMG_ATTN` | `default` | `native` / `flex` / `xformers` 等 |
| `QWENIMG_COMPILE` | `0` | `1` で torch.compile |
| `QWENIMG_DEVICE` | `cuda` | 実行デバイス |
| `COMFYUI_DIR` | `~/ComfyUI` | モデル重みのローカル優先参照先 |

- **GGUF(`gguf-*`)** は VRAM 効率が最も良い(Q4_K_M で約12〜13GB)。ただし現行の diffusers/peft
  では GGUF 量子化 transformer に LoRA を適用できないため、Lightning は使えず steps/cfg は
  通常品質側(30steps/cfg4.0)に自動フォールバックします。
- **fp8-lightning** は bf16 transformer に Lightning 4steps LoRA を fuse してから fp8 化する方式で、
  常に 4steps 高速生成(cfg=1.0)になります(ピークVRAM 約19GB + text_encoder 等)。
- **`QWENIMG_TE_QUANT=nf4`** で共有 text_encoder(bf16 約16GB)を bnb NF4 量子化(約5.5GB)にでき、
  transformer の量子化(GGUF / fp8-lightning)と独立に併用できます。GGUF Q4_K_M と組み合わせると
  常駐 VRAM 合計が約18GB(実測 18.85GB、transformer 約12GB + TE nf4 約5.5GB)まで下がり、
  **単一の 24GB GPU に全ウェイトを常駐**させて Edit / T2I / I2I を動かせます(VAE decode の
  一時ピーク約5GBを足しても24GBに収まる)。
  nf4 はロード時に bf16 で materialize してから量子化するため一時ピーク約13.8GB が乗りますが、
  `QWENIMG_TE_QUANT=nf4` かつ GGUF/fp8-lightning のときは **text_encoder を transformer より
  先にロード**して(自動)、この一時ピークが transformer に上乗せされて 24GB でOOMするのを防いでいます。

## API

### `POST /api/edit`(multipart/form-data)

| フィールド | 型 | 既定 | 説明 |
|---|---|---|---|
| `images` | file[] | (なし) | 参照画像。0枚=T2I / 1〜3枚=Edit / 1枚+strength=I2I |
| `prompt` | str | (必須) | プロンプト |
| `negative_prompt` | str | `""` | ネガティブプロンプト |
| `steps` | int | `4` | 推論ステップ数 |
| `cfg` | float | `1.0` | true_cfg_scale |
| `seed` | int | `-1` | -1 でランダム |
| `lightning` | bool | `true` | Lightning 4steps LoRA を使う |
| `shift` | float | (auto) | scheduler shift |
| `strength` | float | (なし) | 指定すると I2I(画像1枚必須、0<s≤1) |
| `width` / `height` | int | (auto) | T2I の出力解像度(空欄で1024) |

レスポンスは生成画像URL(`image_url`)と、所要時間・ピークVRAM・使用パラメータ・
振り分け結果(`edit_i2i` / `text_to_image`)を含むメタデータ JSON です。

### `GET /api/status`
現在のロード状態・量子化・VRAM 使用量・直近生成メタデータを返します。

### `POST /api/unload`(JSON `{"target": "edit"|"all"}`)
VRAM を解放します。

## 実機検証

RTX PRO 6000 Blackwell + `QWENIMG_QUANT=gguf-q4_k_m` で、T2I / Edit / I2I の3モードすべてが
1つの Edit-2511 transformer で生成できることを確認済みです(ピークVRAM 約37GB)。
