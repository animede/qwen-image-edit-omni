# Qwen-Image-Edit-2511 Omni Server

English | [日本語](README.md)

A self-contained FastAPI server that reuses a single `Qwen-Image-Edit-2511` transformer for image
editing, text-to-image generation (T2I), and image-to-image generation (I2I). The browser UI supports
both English and Japanese.

The repository provides three modes without loading a dedicated T2I transformer such as base
`Qwen-Image` or `Qwen-Image-2512`.

| Input | Mode | Implementation |
|---|---|---|
| No reference image | T2I | Run `QwenImageEditPlusPipeline` with `image=None` |
| 1–3 images, no `strength` | Edit | Standard Plus image conditioning |
| One image and `0 < strength <= 1` | I2I | `QwenImageImg2ImgPipeline` built from shared components |

## Sample UI

![Sample UI of Qwen-Image-Edit-2511 Omni Server](docs/images/ui-sample.png)

See [Reusing an Edit model for T2I and I2I](docs/edit2511-multirole-techniques.en.md) for the
architecture, implementation details, limitations, and failure modes.

## Highlights

- T2I, Edit, and I2I from one Edit-2511 transformer
- Selectable bf16, GGUF, and fp8-lightning loading paths
- Shared transformer, VAE, text encoder, and tokenizer across modes
- Direct Lightning LoRA loading into a GGUF transformer
- One GPU generation at a time; concurrent requests receive HTTP 409
- Lazy model loading and an explicit VRAM unload API
- Responsive dark UI in English and Japanese

## Requirements

- CUDA-capable GPU
- Python 3.12
- PyTorch, Transformers, Accelerate, PEFT, Safetensors, and Hugging Face Hub
- Diffusers from git main

The following example creates a venv that inherits an existing ComfyUI Python environment.

```bash
/path/to/comfy-env/bin/python3 -m venv --system-site-packages venv
echo "/path/to/comfy-env/lib/python3.12/site-packages" \
  > venv/lib/python3.12/site-packages/comfy_env.pth

venv/bin/pip install fastapi "uvicorn[standard]" python-multipart
venv/bin/pip install \
  "git+https://github.com/huggingface/diffusers"
```

Diffusers main is required because the implementation relies on the Edit pipeline's internal prompt
path being able to handle `image=None`. The installed package is not modified. Instead,
[edit_text_only.py](edit_text_only.py) adjusts only the call boundary at runtime.

## Start the server

Recommended GGUF Q4_K_M configuration:

```bash
cd /path/to/qwen-image-edit-omni
QWENIMG_QUANT=gguf-q4_k_m \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8602
```

Open `http://localhost:8602/`. Models are loaded lazily on the first generation request. Weights are
resolved from the ComfyUI model directories first and downloaded from Hugging Face Hub when absent.

## Selecting a mode in the UI

- T2I: enter a prompt without selecting a reference image.
- Edit: select 1–3 reference images and leave `strength` blank.
- I2I: select exactly one image and set `strength`.

With Lightning enabled, the effective defaults are normally `steps=4`, `cfg=1.0`, and `shift=3.0`.
Because CFG is 1.0, the negative prompt has no practical effect in this mode.

## Environment variables

| Variable | Default | Description |
|---|---:|---|
| `QWENIMG_QUANT` | `none` | `none` (bf16), a value such as `gguf-q4_k_m`, or `fp8-lightning` |
| `QWENIMG_TE_QUANT` | `none` | Load the text encoder as `none` (bf16) or `nf4` |
| `QWENIMG_OFFLOAD` | `auto` | `none` / `group` / `group_lowvram` / `model_cpu` |
| `QWENIMG_ATTN` | `default` | Attention backend such as `native`, `flex`, or `xformers` |
| `QWENIMG_COMPILE` | `0` | Set to `1` to enable `torch.compile` |
| `QWENIMG_DEVICE` | `cuda` | Execution device |
| `COMFYUI_DIR` | `~/ComfyUI` | ComfyUI directory searched first for local weights |

### Quantization and Lightning

- GGUF prioritizes VRAM efficiency. The Lightning adapter is loaded directly into the transformer on
  CPU before the transformer is moved to GPU.
- fp8-lightning fuses the adapter into a bf16 transformer and converts storage to fp8. Lightning cannot
  be disabled after fusion.
- bf16 uses the most memory and supports ordinary pipeline-level adapter switching.
- If adapter activation fails, the server avoids running an undistilled model at four steps and falls
  back to `30 steps / cfg 4.0` when necessary.

`QWENIMG_TE_QUANT=nf4` reduces the text encoder to approximately 5.5 GB. With GGUF, the text encoder is
loaded first to avoid adding the temporary NF4 conversion peak on top of an already resident transformer.

## API

### `POST /api/edit`

Accepts `multipart/form-data`.

| Field | Type | Default | Description |
|---|---|---:|---|
| `images` | file[] | none | 0 images=T2I, 1–3=Edit, 1+strength=I2I |
| `prompt` | string | required | Generation description or edit instruction |
| `negative_prompt` | string | `""` | Negative prompt |
| `steps` | integer | `4` | Number of inference steps |
| `cfg` | number | `1.0` | `true_cfg_scale` |
| `seed` | integer | `-1` | `-1` selects a random seed |
| `lightning` | boolean | `true` | Enable the Lightning four-step adapter |
| `shift` | number | automatic | Scheduler shift |
| `strength` | number | none | I2I strength; `0 < strength <= 1`, exactly one image required |
| `width` / `height` | integer | automatic | Output dimensions, rounded to multiples of 16 |

T2I example:

```bash
curl -X POST http://localhost:8602/api/edit \
  -F 'prompt=A cinematic photograph of a red apple on a wooden table' \
  -F 'steps=4' -F 'cfg=1.0' -F 'lightning=true' \
  -F 'width=1024' -F 'height=1024'
```

The response includes `image_url`, effective parameters, generation time, peak VRAM, and the selected
sub-mode.

### `GET /api/status`

Returns load state, quantization, offload mode, VRAM information, and a summary of the latest generation.

### `POST /api/unload`

```json
{"target": "edit"}
```

`target` may be `edit` or `all`. The I2I pipeline is released with the Edit group because it retains a
reference to the same transformer.

## Repository layout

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

## Validation and caveats

- T2I, Edit, and I2I with GGUF Q4_K_M have been tested on an NVIDIA RTX PRO 6000 Blackwell.
- Quality depends on the model, quantization, adapter, effective shift, resolution, and prompt.
- `edit_text_only.py` replaces two known fragments in the current Diffusers function source. If a future
  version removes those fragments, only T2I fails explicitly; the standard Edit path remains unchanged.
- This is a minimal evaluation and research server. Authentication, rate limiting, and a persistent job
  queue are outside its scope.

## Technical documentation

- [EditモデルをT2I/I2Iへ流用する技術（日本語）](docs/edit2511-multirole-techniques.md)
- [Reusing an Edit model for T2I and I2I (English)](docs/edit2511-multirole-techniques.en.md)

## License

This project is licensed under the [Apache License 2.0](LICENSE). Models, model weights, and third-party
dependencies may be subject to their respective upstream licenses.
