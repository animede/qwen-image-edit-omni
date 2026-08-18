# Reusing Qwen-Image-Edit-2511 for T2I and I2I

English | [日本語](edit2511-multirole-techniques.md)

## 1. Objective

Image generation, image editing, and img2img are usually exposed through task-specific models or
pipelines. This implementation loads one `Qwen-Image-Edit-2511` transformer and assigns it three roles.

| Role | Pipeline | Condition |
|---|---|---|
| Edit | `QwenImageEditPlusPipeline` | 1–3 reference images |
| T2I-like generation | The same Edit pipeline | `image=None` |
| I2I-like generation | `QwenImageImg2ImgPipeline` | Components borrowed by reference from Edit |

The goal is more than API consolidation. Avoiding a second large transformer reduces VRAM use and
eliminates unload/reload delays when switching tasks.

## 2. Shared architecture

The process has the following ownership structure.

```text
Qwen-Image-Edit-2511 transformer
              │
              ├── QwenImageEditPlusPipeline ── Edit / T2I
              │
              └── QwenImageImg2ImgPipeline ─── I2I

VAE / text encoder / tokenizer from Qwen/Qwen-Image
              └── The same instances are referenced by both pipelines
```

Only the I2I pipeline object and its scheduler are newly constructed. The transformer, VAE, text encoder,
and tokenizer are not copied. Creating the I2I pipeline therefore adds no second set of model weights to
VRAM.

## 3. T2I: calling the Edit pipeline without an image

### 3.1 Most internals already support the case

The internals of `QwenImageEditPlusPipeline.__call__()` already contain useful image-free behavior:

- an image-free prompt template,
- pure noise latent creation through `prepare_latents(None)`, and
- denoising logic guarded by `image_latents is not None`.

Two call-boundary details still fail with `image=None`:

1. image size discovery dereferences `image.size` unconditionally;
2. condition-image variables are initialized only inside the image-present branch.

### 3.2 A narrow runtime patch

[edit_text_only.py](../edit_text_only.py) obtains the current
`QwenImageEditPlusPipeline.__call__` source with `inspect.getsource()`, replaces only those two fragments,
and compiles the result as a separate function.

Conceptually, the patch adds:

```python
if image is None:
    image_size = (width or 1024, height or 1024)
else:
    image_size = image[-1].size if isinstance(image, list) else image.size

condition_images = None
vae_images = None
vae_image_sizes = []
condition_image_sizes = []
```

The installed Diffusers package is not modified. The patched callable is built once, cached, and used only
when the request contains no reference images. Image-backed Edit always uses the original
`pipe(image=[...])` path, containing the patch's regression surface.

If a future Diffusers version changes the source so the expected fragments cannot be found, construction
raises `RuntimeError` instead of silently producing a malformed function. Standard Edit remains available.

## 4. I2I: constructing another pipeline from Edit components

The major objects required by `QwenImageImg2ImgPipeline` already exist in the Edit pipeline.

```python
i2i_pipe = QwenImageImg2ImgPipeline(
    scheduler=FlowMatchEulerDiscreteScheduler.from_config(edit_pipe.scheduler.config),
    vae=edit_pipe.vae,
    text_encoder=edit_pipe.text_encoder,
    tokenizer=edit_pipe.tokenizer,
    transformer=edit_pipe.transformer,
)
```

### Why the scheduler is cloned

A scheduler does not contain model weights, but `set_timesteps()` gives it request-specific mutable state,
including `timesteps` and `sigmas`. Sharing the exact scheduler instance between Edit and I2I could mix
state across sequential calls or future concurrency. The configuration is copied into an independent
scheduler for that reason.

### Prompt semantics

- Edit expects an instruction such as “change the background to night.”
- I2I works better with a description of the desired result, such as “a person standing in a city at night.”

Lower `strength` preserves more of the input. Higher values devote more of the trajectory to reconstruction
from noise. The API accepts `0 < strength <= 1` and requires exactly one reference image.

## 5. Lightning LoRA and quantization

### 5.1 bf16

The normal pipeline-level `load_lora_weights()` path loads an adapter named `lightning`. It is disabled
initially and toggled per request.

With PEFT, calling only `set_adapters()` after `disable_lora()` may not clear the internal disable flag.
Activation therefore uses this order:

```python
pipe.enable_lora()
pipe.set_adapters(["lightning"], adapter_weights=[1.0])
```

Without `enable_lora()`, the UI can report Lightning as enabled while the adapter is a no-op during forward.

### 5.2 GGUF

Pipeline-level target discovery may not recognize GGUF's `GGUFLinear` layers. This implementation converts
the LoRA state dict to Diffusers format and loads it directly into the transformer.

```python
converted = _convert_non_diffusers_qwen_lora_to_diffusers(state_dict)
transformer.load_lora_adapter(
    converted,
    adapter_name="lightning",
    prefix="transformer",
)
```

This must run while the transformer is still on CPU, before it is moved to GPU. The adapter is disabled once
after loading and later activated per request with the `enable_lora()` sequence above.

### 5.3 fp8-lightning

The adapter is fused into the bf16 transformer, after which layerwise casting changes storage to fp8. Since
the adapter becomes part of the weights, Lightning cannot be disabled per request.

### 5.4 Quality-preserving fallback

Running an undistilled model at four steps and CFG 1.0 severely reduces quality. If Lightning is requested
but unavailable, the server raises low step counts to 30 and low CFG values to 4.0 before generation.

## 6. The scheduler shift trap

Qwen-Image's `FlowMatchEulerDiscreteScheduler` uses `use_dynamic_shifting=true`. In this mode, setting

```python
scheduler.config["shift"] = 3.0
```

does not control the effective schedule. The pipeline derives `mu` from `base_shift`, `max_shift`, and the
image sequence length. To keep the effective shift at the value expected by the Lightning adapter, both
endpoints must be fixed to the logarithm of that value.

```python
log_shift = math.log(3.0)
scheduler.config["base_shift"] = log_shift
scheduler.config["max_shift"] = log_shift
```

Without this fix, image-free T2I in particular can run at a schedule that differs from the distillation
condition, producing hazy output and lost detail. The ordinary `shift` key is used only when dynamic shifting
is disabled.

## 7. Request dispatch

`POST /api/edit` chooses the mode entirely from its input.

```text
Is strength set?
├── Yes: exactly one image and 0 < strength <= 1 → I2I
└── No
    ├── zero images → T2I
    └── one to three images → Edit
```

A non-blocking process lock allows one GPU generation at a time. A competing request receives HTTP 409
instead of growing an unbounded in-process queue.

## 8. Images and resolution

Reference images are converted to RGB, resized to approximately 1024² total pixels while preserving aspect
ratio, and rounded to multiples of 16. When T2I dimensions are absent, the runtime patch uses 1024×1024.

I2I passes one PIL image through `image=`. Standard Edit always passes a list, even for one image:

```python
pipe(image=[image], ...)
```

Preserving this shape is important for behavior consistent with Plus multi-image conditioning.

## 9. Loading, VRAM, and unloading

Models are loaded lazily on the first generation request. The shared group owns the VAE, text encoder, and
tokenizer. The Edit group owns the transformer, Edit pipeline, I2I pipeline, and cached T2I callable.

`QWENIMG_TE_QUANT=nf4` can reduce the text encoder to approximately 5.5 GB. NF4 loading temporarily
materializes a larger representation, so in GGUF/fp8-lightning configurations the text encoder is loaded
before the transformer to avoid stacking both peaks.

Unloading must release every retaining reference:

- Edit pipeline,
- I2I pipeline,
- transformer,
- scheduler and processor,
- cached T2I callable, and
- optionally the shared VAE, text encoder, and tokenizer.

Leaving the I2I pipeline alive retains the transformer, so calling `empty_cache()` alone cannot release its
VRAM.

## 10. Limits and applicability

- T2I through an Edit model is mechanically valid, but the model was not trained with the same objective as
  a dedicated T2I model.
- Quality comparisons must hold prompt, seed, resolution, quantization, adapter, and effective shift constant.
- External networks trained against model-specific representations, such as ControlNet, are not guaranteed
  to remain accurate merely because components are structurally compatible.
- The runtime patch depends on the upstream Diffusers source shape and requires tests plus explicit failure.
- The current server assumes a single process and one generation at a time.

## 11. Validation checklist

After changing the implementation, verify at least the following:

1. T2I with no image, Lightning enabled, four steps, and effective shift 3.0.
2. Edit with one image passed as a list, checking identity and instruction adherence.
3. I2I with one image and several strength values, checking input preservation.
4. Lightning ON and OFF do not produce pixel-identical output for the same seed.
5. Dynamic shift sets `base_shift == max_shift == log(requested_shift)`.
6. Unload drops the I2I pipeline reference and releases VRAM.
7. GGUF adapter loading succeeds before the transformer moves to GPU.

The repository includes regression coverage for scheduler shifting and LoRA reactivation.
