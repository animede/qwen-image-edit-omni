# Qwen-Image-Edit-2511をT2I / I2Iへ流用する技術

[English](edit2511-multirole-techniques.en.md) | 日本語

## 1. 目的

通常、画像生成、画像編集、img2imgは用途別のモデルやパイプラインとして扱われます。本実装は
`Qwen-Image-Edit-2511`のtransformerを1つだけロードし、次の3役を切り替えます。

| 役割 | パイプライン | 条件 |
|---|---|---|
| Edit | `QwenImageEditPlusPipeline` | 参照画像1〜3枚 |
| T2I相当 | 同じEditパイプライン | `image=None` |
| I2I相当 | `QwenImageImg2ImgPipeline` | Editの部品を参照共有 |

狙いは単なるAPI統合ではありません。巨大なtransformerを複数ロードせず、モデル切り替えに伴う
unload/reloadとVRAM消費を抑えることです。

## 2. 共有アーキテクチャ

プロセス内には次の共有部品があります。

```text
Qwen-Image-Edit-2511 transformer
              │
              ├── QwenImageEditPlusPipeline ── Edit / T2I
              │
              └── QwenImageImg2ImgPipeline ─── I2I

Qwen/Qwen-Image由来の VAE / text encoder / tokenizer
              └── 両パイプラインから同一インスタンスを参照
```

I2I用に新しく作るのはpipelineオブジェクトとschedulerだけです。transformer、VAE、text encoder、
tokenizerはコピーせず、同じPythonオブジェクトを渡します。したがってI2Iパイプラインの構築自体は
モデル重みの追加VRAMを要求しません。

## 3. T2I: Editパイプラインを画像なしで呼ぶ

### 3.1 内部処理はほぼ対応済み

`QwenImageEditPlusPipeline.__call__()`の内部には、画像がない場合にも使える処理があります。

- 画像なし用のプロンプトテンプレート
- `prepare_latents(None)`からの純粋なノイズlatent生成
- `image_latents is not None`で保護されたdenoise処理

しかし呼び出し口には、`image=None`で失敗する箇所が残っています。

1. `image.size`を無条件に参照する画像サイズ取得
2. 画像ありブロック内でしか初期化されない条件画像用変数

### 3.2 局所的なランタイムパッチ

[edit_text_only.py](../edit_text_only.py)は`inspect.getsource()`で現在の
`QwenImageEditPlusPipeline.__call__`を取得し、上記2箇所だけを置換して別関数としてコンパイルします。

概念的には次の変更です。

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

Diffusersのインストール自体は変更しません。パッチ済み関数は初回に構築してキャッシュし、参照画像が
0枚のときだけ使います。画像ありEditは常にオリジナルの`pipe(image=[...])`を通るため、T2Iパッチの
影響範囲を限定できます。

置換対象が将来のDiffusers更新で消えた場合は、黙って不正な関数を作らず`RuntimeError`にします。
この場合も通常Edit経路は影響を受けません。

## 4. I2I: Editの部品から別パイプラインを組み立てる

`QwenImageImg2ImgPipeline`が要求する主要部品は、Editパイプラインがすでに保持しています。

```python
i2i_pipe = QwenImageImg2ImgPipeline(
    scheduler=FlowMatchEulerDiscreteScheduler.from_config(edit_pipe.scheduler.config),
    vae=edit_pipe.vae,
    text_encoder=edit_pipe.text_encoder,
    tokenizer=edit_pipe.tokenizer,
    transformer=edit_pipe.transformer,
)
```

### schedulerだけを複製する理由

schedulerはモデル重みではありませんが、`set_timesteps()`によって`timesteps`や`sigmas`などの
リクエスト固有状態を持ちます。EditとI2Iで同じschedulerインスタンスまで共有すると、連続した要求や
将来の並行化で状態が混線する可能性があります。このため設定だけをコピーし、独立したschedulerを
作ります。

### プロンプトの意味

- Edit: 「背景を夜に変更する」のような編集命令
- I2I: 「夜の街に立つ人物」のような完成画像の記述

I2Iの`strength`が小さいほど入力を保ち、大きいほどノイズからの再構成割合が増えます。本APIは
`0 < strength <= 1`を受け付け、参照画像をちょうど1枚要求します。

## 5. Lightning LoRAと量子化

### 5.1 bf16

通常のpipeline-level `load_lora_weights()`で`lightning` adapterをロードします。初期状態では
無効化し、要求ごとに切り替えます。

PEFTでは`disable_lora()`後に`set_adapters()`を呼ぶだけでは、内部の無効化フラグが解除されない
場合があります。したがって有効化順序は次のとおりです。

```python
pipe.enable_lora()
pipe.set_adapters(["lightning"], adapter_weights=[1.0])
```

この`enable_lora()`がないと、UI上はLightning ONでもforwardにLoRAが作用しないno-opになり得ます。

### 5.2 GGUF

GGUFの`GGUFLinear`はpipeline-levelのターゲット探索で扱えない場合があります。本実装ではLoRAを
Diffusers形式へ変換し、transformerへ直接ロードします。

```python
converted = _convert_non_diffusers_qwen_lora_to_diffusers(state_dict)
transformer.load_lora_adapter(
    converted,
    adapter_name="lightning",
    prefix="transformer",
)
```

この処理はtransformerをGPUへ移す前のCPU上で行います。ロード後に一度無効化し、生成要求時に
上記の`enable_lora()`順序で有効化します。

### 5.3 fp8-lightning

bf16 transformerへLightning LoRAをfuseした後、layerwise castingでfp8ストレージへ変換します。
LoRAは重みに焼き込まれているため、生成要求ごとの無効化はできません。

### 5.4 失敗時の品質保護

Lightningを要求したのにLoRAが利用できない場合、4 steps / CFG 1.0のまま実行すると品質が大きく
落ちます。そのため、少ステップ指定なら30 stepsへ、低CFGなら4.0へ自動的にフォールバックします。

## 6. scheduler shiftの注意点

Qwen-Imageの`FlowMatchEulerDiscreteScheduler`は`use_dynamic_shifting=true`です。この場合、単に

```python
scheduler.config["shift"] = 3.0
```

としても、その値は実効スケジュールに使われません。パイプラインは`base_shift`、`max_shift`、
画像sequence lengthから`mu`を計算します。Lightning LoRAが想定する実効shiftを3.0に固定するには、
次のように両端を同じ値へ設定します。

```python
log_shift = math.log(3.0)
scheduler.config["base_shift"] = log_shift
scheduler.config["max_shift"] = log_shift
```

これを行わない場合、特に参照画像のないT2Iでは実効shiftが学習条件から外れ、霧がかった画像や
ディテール崩壊につながります。dynamic shiftingが無効なschedulerだけは通常の`shift`キーを使います。

## 7. リクエストの振り分け

`POST /api/edit`は入力だけでモードを決めます。

```text
strengthあり?
├── Yes: 画像が1枚かつ 0 < strength <= 1 → I2I
└── No
    ├── 画像0枚 → T2I
    └── 画像1〜3枚 → Edit
```

GPU処理はnon-blocking lockで同時1件に制限します。実行中に別要求が来た場合、待ち行列を無制限に
積まずHTTP 409を返します。

## 8. 画像と解像度

参照画像はRGBへ変換し、アスペクト比を保ったまま総画素数が約1024²になるようリサイズし、各辺を
16の倍数へ丸めます。T2Iの幅・高さが未指定ならパッチ側で1024×1024を基準にします。

I2Iは単体PIL画像を`image=`へ渡します。通常Editは、画像が1枚でも必ずリストで渡します。

```python
pipe(image=[image], ...)
```

Plusパイプラインではこの形を維持することが複数画像条件付けとの一貫性に重要です。

## 9. ロード、VRAM、解放

モデルは最初の生成時に遅延ロードします。共有グループはVAE、text encoder、tokenizerを保持し、
Editグループはtransformer、Edit pipeline、I2I pipeline、T2I用パッチ関数を保持します。

`QWENIMG_TE_QUANT=nf4`ではtext encoderを約5.5GBへ圧縮できます。ただしNF4ロード時は一度bf16で
materializeする一時ピークがあるため、GGUF/fp8-lightning構成ではtext encoderを先にロードします。

解放時には次の参照をまとめて破棄する必要があります。

- Edit pipeline
- I2I pipeline
- transformer
- scheduler / processor
- T2I用パッチ関数キャッシュ
- 必要に応じて共有VAE / text encoder / tokenizer

I2I pipelineを残すとtransformerへの参照が残り、`empty_cache()`を呼んでもVRAMは解放されません。

## 10. 制約と適用範囲

- EditモデルのT2Iは「機構的に実行可能」であって、専用T2Iモデルと同じ学習目的ではありません。
- 品質比較はプロンプト、seed、解像度、量子化、LoRA、実効shiftを揃えて行う必要があります。
- ControlNetのようにベースモデル固有の内部表現へ学習された外部ネットワークは、部品を共有できる
  だけでは精度互換を保証できません。
- ランタイムパッチは上流Diffusersのソース形状に依存します。テストと明示的な失敗処理が必要です。
- 現在のサーバーは単一プロセス・単一GPU生成を前提にしています。

## 11. 検証チェックリスト

実装を更新した場合は最低限、次を確認します。

1. T2I: 画像なし、Lightning ON、4 steps、shift 3.0
2. Edit: 画像1枚をリストで渡し、同一性と指示追従を確認
3. I2I: 画像1枚、複数のstrengthで入力保持率を確認
4. Lightning ON/OFFが同一seedでピクセル完全一致しないこと
5. dynamic shift時に`base_shift == max_shift == log(requested_shift)`であること
6. unload後にI2I pipelineを含む参照が消え、VRAMが解放されること
7. GGUF LoRAのロードがGPU移動前に成功すること

このリポジトリにはscheduler shiftとLoRA再有効化を確認する回帰テストも含まれます。
