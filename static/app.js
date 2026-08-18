// Qwen-Image-Edit-2511 統合UI フロントエンド(素のJS、外部ライブラリなし)

const gallery = []; // セッション内蓄積(生成結果のメタデータ+画像URL)

// --- 日本語 / English ---
const messages = {
  ja: {
    appTitleSuffix: "統合UI", appSubtitle: "1つの Edit モデルで Edit / T2I / I2I を生成します(参照画像の枚数と strength で自動判定)",
    statusLoading: "ステータス取得中...", refresh: "更新", unloadLabel: "解放:", all: "全て",
    generate: "生成", modeGuide: "参照画像 0枚 = テキストのみ T2I / 1〜3枚 = Edit / 1枚 + strength 指定 = I2I",
    referenceImages: "参照画像(最大3枚。複数選択可。0枚ならテキストのみT2I)", prompt: "プロンプト",
    promptPlaceholder: "生成/編集内容を指示してください", negativePrompt: "ネガティブプロンプト",
    negativeHint: "Lightning使用時(cfg=1.0)はネガティブプロンプトは効きません。",
    seedLabel: "seed(-1でランダム)", shiftLabel: "shift(空欄で既定値)",
    strengthLabel: "strength(空欄=通常Edit / 指定=I2I。画像1枚必須)",
    widthLabel: "width(空欄で自動推定)", heightLabel: "height(空欄で自動推定)",
    lightningLabel: "Lightning 4steps LoRA を使う(既定ON。steps=4, true_cfg_scale=1.0, shift=3.0)",
    generateButton: "生成", resultPlaceholder: "生成結果はここに表示されます", history: "生成結果",
    statusFailed: "ステータス取得に失敗しました", cudaDisabled: "VRAM: CUDA無効", loaded: "ロード済", unloaded: "未ロード",
    loraUnavailable: " LoRA利用不可", lightningMerged: " Lightning焼込済", gpuBusy: " [GPU使用中]",
    offloadPending: "offload=未確定(初回ロード時に決定)", last: "直近", unloadFailed: "解放に失敗しました",
    count: n => `${n} 件`, seconds: "秒", random: "ランダム", defaultValue: "既定", mode: "モード",
    elapsed: "生成時間", peakVram: "ピークVRAM", size: "サイズ", refs: "参照画像枚数", quant: "量子化",
    fallback: "フォールバック", warning: "注意", lightning: "Lightning",
  },
  en: {
    appTitleSuffix: "Unified UI", appSubtitle: "Generate Edit / T2I / I2I with a single Edit model (mode is selected from reference images and strength).",
    statusLoading: "Loading status...", refresh: "Refresh", unloadLabel: "Unload:", all: "All",
    generate: "Generate", modeGuide: "0 reference images = T2I / 1–3 images = Edit / 1 image + strength = I2I",
    referenceImages: "Reference images (up to 3; multiple selection supported; none for T2I)", prompt: "Prompt",
    promptPlaceholder: "Describe what you want to generate or edit", negativePrompt: "Negative prompt",
    negativeHint: "The negative prompt has no effect when using Lightning (CFG 1.0).",
    seedLabel: "Seed (-1 for random)", shiftLabel: "Shift (blank for default)",
    strengthLabel: "Strength (blank for Edit; requires one image for I2I)",
    widthLabel: "Width (blank for auto)", heightLabel: "Height (blank for auto)",
    lightningLabel: "Use Lightning 4-step LoRA (default ON; steps=4, true_cfg_scale=1.0, shift=3.0)",
    generateButton: "Generate", resultPlaceholder: "The generated image will appear here", history: "Generation history",
    statusFailed: "Failed to retrieve status", cudaDisabled: "VRAM: CUDA unavailable", loaded: "Loaded", unloaded: "Not loaded",
    loraUnavailable: " LoRA unavailable", lightningMerged: " Lightning merged", gpuBusy: " [GPU busy]",
    offloadPending: "offload=pending (resolved on first load)", last: "Last", unloadFailed: "Failed to unload",
    count: n => `${n} item${n === 1 ? "" : "s"}`, seconds: "sec", random: "Random", defaultValue: "Default", mode: "Mode",
    elapsed: "Generation time", peakVram: "Peak VRAM", size: "Size", refs: "Reference images", quant: "Quantization",
    fallback: "Fallback", warning: "Warning", lightning: "Lightning",
  },
};

let currentLang = localStorage.getItem("qwenimg-lang") || (navigator.language.startsWith("ja") ? "ja" : "en");
function t(key, ...args) {
  const value = messages[currentLang][key] ?? messages.ja[key] ?? key;
  return typeof value === "function" ? value(...args) : value;
}
function applyLanguage() {
  document.documentElement.lang = currentLang;
  document.title = currentLang === "ja"
    ? "Qwen-Image-Edit-2511 統合UI(Edit/T2I/I2I)"
    : "Qwen-Image-Edit-2511 Unified UI (Edit/T2I/I2I)";
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => { el.placeholder = t(el.dataset.i18nPlaceholder); });
  document.getElementById("lang-toggle").textContent = currentLang === "ja" ? "English" : "日本語";
  document.getElementById("gallery-count").textContent = t("count", gallery.length);
  if (gallery.length) {
    showLatestResult(gallery[gallery.length - 1]);
    renderGallery();
  }
  refreshStatus();
}

function localizeServerError(message) {
  if (currentLang === "ja") return message;
  const replacements = [
    [/別の生成が実行中です。しばらく待ってから再試行してください。/g, "Another generation is in progress. Please try again shortly."],
    [/strength は 0 より大きく 1 以下で指定してください。/g, "Strength must be greater than 0 and no more than 1."],
    [/strength 指定時\(Edit-I2I\)は参照画像をちょうど1枚アップロードしてください。/g, "Edit-I2I requires exactly one reference image when strength is set."],
    [/参照画像は最大3枚までです。/g, "You can upload up to three reference images."],
    [/画像の読み込みに失敗しました/g, "Failed to load the image"],
    [/生成に失敗しました/g, "Generation failed"],
  ];
  return replacements.reduce((text, [pattern, replacement]) => text.replace(pattern, replacement), message);
}
document.getElementById("lang-toggle").addEventListener("click", () => {
  currentLang = currentLang === "ja" ? "en" : "ja";
  localStorage.setItem("qwenimg-lang", currentLang);
  applyLanguage();
});

// --- ステータスバー ---
async function refreshStatus() {
  const el = document.getElementById("status-text");
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const vram = data.vram
      ? (currentLang === "ja"
        ? `VRAM: ${data.vram.allocated_gb.toFixed(1)}GB使用中 / ピーク${data.vram.max_allocated_gb.toFixed(1)}GB / 空き${data.vram.free_gb.toFixed(1)}GB / 総量${data.vram.total_gb.toFixed(1)}GB`
        : `VRAM: ${data.vram.allocated_gb.toFixed(1)}GB used / peak ${data.vram.max_allocated_gb.toFixed(1)}GB / free ${data.vram.free_gb.toFixed(1)}GB / total ${data.vram.total_gb.toFixed(1)}GB`)
      : t("cudaDisabled");
    const editQuant = data.edit_loaded
      ? `(quant=${data.edit_quant || "bf16/fp8"}${data.edit_lora_available === false ? t("loraUnavailable") : ""}${data.edit_lightning_merged ? t("lightningMerged") : ""})`
      : "";
    const loaded = `Edit: ${data.edit_loaded ? t("loaded") + editQuant : t("unloaded")}`;
    const busy = data.gpu_busy ? t("gpuBusy") : "";
    const offload = data.offload_mode ? `offload=${data.offload_mode}` : t("offloadPending");
    const last = data.last_generation && data.last_generation.mode
      ? ` / ${t("last")}: ${data.last_generation.mode} ${data.last_generation.elapsed_s.toFixed(1)}s`
      : "";
    el.textContent = `${loaded} / ${offload} / ${vram}${busy}${last}`;
  } catch (e) {
    el.textContent = t("statusFailed");
  }
}
document.getElementById("status-refresh-btn").addEventListener("click", refreshStatus);
applyLanguage();
setInterval(refreshStatus, 8000);

// --- 解放ボタン ---
async function unload(target) {
  try {
    const res = await fetch("/api/unload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target }),
    });
    await res.json();
    refreshStatus();
  } catch (e) {
    alert(t("unloadFailed") + ": " + e);
  }
}
document.getElementById("unload-edit-btn").addEventListener("click", () => unload("edit"));
document.getElementById("unload-all-btn").addEventListener("click", () => unload("all"));

// --- ギャラリー ---
function subMode(item) {
  if (item.edit_i2i) return "I2I";
  if (item.text_to_image) return "T2I";
  return "EDIT";
}

function renderGallery() {
  const grid = document.getElementById("gallery-grid");
  document.getElementById("gallery-count").textContent = t("count", gallery.length);
  grid.innerHTML = "";
  for (let i = gallery.length - 1; i >= 0; i--) {
    const item = gallery[i];
    const card = document.createElement("div");
    card.className = "gallery-card";

    const img = document.createElement("img");
    img.src = item.image_url;
    img.alt = subMode(item);
    img.addEventListener("click", () => openLightbox(item.image_url));
    card.appendChild(img);

    const body = document.createElement("div");
    body.className = "gallery-card-body";

    const modeTag = document.createElement("span");
    modeTag.className = "gallery-card-mode mode-edit";
    modeTag.textContent = subMode(item);
    body.appendChild(modeTag);

    const meta = document.createElement("div");
    meta.className = "gallery-card-meta";
    const rows = [
      [t("elapsed"), item.elapsed_s != null ? `${item.elapsed_s.toFixed(2)} ${t("seconds")}` : "-"],
      [t("peakVram"), item.peak_vram_gb != null ? `${item.peak_vram_gb.toFixed(2)} GB` : "-"],
      ["steps", item.steps],
      ["cfg", item.cfg],
      ["shift", item.shift != null ? item.shift : t("defaultValue")],
      ["seed", item.seed != null ? item.seed : t("random")],
      [t("lightning"), item.lightning ? "ON" : "OFF"],
    ];
    if (item.strength != null) rows.push(["strength", item.strength]);
    if (item.width) rows.push([t("size"), `${item.width}x${item.height}`]);
    rows.push([t("refs"), item.num_reference_images]);
    if (item.quant) rows.push([t("quant"), item.quant]);
    if (item.edit_transformer_fallback) rows.push([t("fallback"), "2509 fp8"]);
    if (item.lightning_unavailable_reason) rows.push([t("warning"), item.lightning_unavailable_reason]);
    rows.forEach(([k, v]) => {
      const row = document.createElement("div");
      row.innerHTML = `<span class="key">${k}</span><span class="val">${v}</span>`;
      meta.appendChild(row);
    });
    body.appendChild(meta);

    const promptEl = document.createElement("div");
    promptEl.className = "gallery-card-prompt";
    promptEl.textContent = item.prompt || "";
    body.appendChild(promptEl);

    card.appendChild(body);
    grid.appendChild(card);
  }
}

// --- 最新結果(diffusers-serverと同じ右カラム表示) ---
function showLatestResult(item) {
  const panel = document.getElementById("edit-result-panel");
  panel.innerHTML = "";

  const img = document.createElement("img");
  img.className = "result-panel-image";
  img.src = item.image_url;
  img.alt = subMode(item);
  img.addEventListener("click", () => openLightbox(item.image_url));
  panel.appendChild(img);

  const meta = document.createElement("div");
  meta.className = "result-panel-meta";
  const rows = [
    [t("mode"), subMode(item)],
    [t("elapsed"), item.elapsed_s != null ? `${item.elapsed_s.toFixed(2)} ${t("seconds")}` : "-"],
    [t("peakVram"), item.peak_vram_gb != null ? `${item.peak_vram_gb.toFixed(2)} GB` : "-"],
    ["steps / cfg", `${item.steps} / ${item.cfg}`],
    ["shift", item.shift != null ? item.shift : t("defaultValue")],
    ["seed", item.seed != null ? item.seed : t("random")],
  ];
  if (item.strength != null) rows.push(["strength", item.strength]);
  if (item.width && item.height) rows.push([t("size"), `${item.width} × ${item.height}`]);
  rows.forEach(([key, value]) => {
    const row = document.createElement("div");
    const keyEl = document.createElement("span");
    keyEl.className = "key";
    keyEl.textContent = key;
    const valueEl = document.createElement("span");
    valueEl.className = "val";
    valueEl.textContent = value;
    row.append(keyEl, valueEl);
    meta.appendChild(row);
  });
  panel.appendChild(meta);

  const prompt = document.createElement("div");
  prompt.className = "result-panel-prompt";
  prompt.textContent = item.prompt || "";
  panel.appendChild(prompt);
}

// --- ライトボックス ---
function openLightbox(src) {
  const lb = document.getElementById("lightbox");
  document.getElementById("lightbox-img").src = src;
  lb.classList.remove("hidden");
}
document.getElementById("lightbox").addEventListener("click", () => {
  document.getElementById("lightbox").classList.add("hidden");
});

// --- 共通ヘルパー ---
function showError(id, msg) {
  const el = document.getElementById(id);
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.classList.remove("hidden");
    el.textContent = msg;
  }
}

function setFormBusy(form, busy) {
  form.querySelectorAll("button, input, textarea").forEach((el) => (el.disabled = busy));
}

async function handleJsonResponse(res) {
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

// --- 生成フォーム ---
document.getElementById("edit-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const form = ev.target;
  showError("edit-error", null);
  const fd = new FormData(form);
  fd.set("lightning", form.querySelector('[name="lightning"]').checked ? "true" : "false");
  if (!fd.get("shift")) fd.delete("shift");
  if (!fd.get("strength")) fd.delete("strength");
  if (!fd.get("width")) fd.delete("width");
  if (!fd.get("height")) fd.delete("height");
  // ファイル未選択時は空の images エントリを送らない(0枚=テキストのみT2I)。
  const fileInput = form.querySelector('[name="images"]');
  if (!fileInput.files.length) fd.delete("images");
  setFormBusy(form, true);
  try {
    const res = await fetch("/api/edit", { method: "POST", body: fd });
    const data = await handleJsonResponse(res);
    gallery.push(data);
    showLatestResult(data);
    renderGallery();
  } catch (e) {
    showError("edit-error", localizeServerError(e.message));
  } finally {
    setFormBusy(form, false);
    refreshStatus();
  }
});
