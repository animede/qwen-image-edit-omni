// Qwen-Image-Edit-2511 統合UI フロントエンド(素のJS、外部ライブラリなし)

const gallery = []; // セッション内蓄積(生成結果のメタデータ+画像URL)

// --- ステータスバー ---
async function refreshStatus() {
  const el = document.getElementById("status-text");
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const vram = data.vram
      ? `VRAM: ${data.vram.allocated_gb.toFixed(1)}GB使用中 / ピーク${data.vram.max_allocated_gb.toFixed(1)}GB / 空き${data.vram.free_gb.toFixed(1)}GB / 総量${data.vram.total_gb.toFixed(1)}GB`
      : "VRAM: CUDA無効";
    const editQuant = data.edit_loaded
      ? `(quant=${data.edit_quant || "bf16/fp8"}${data.edit_lora_available === false ? " LoRA非対応" : ""}${data.edit_lightning_merged ? " Lightning焼込済" : ""})`
      : "";
    const loaded = `Edit:${data.edit_loaded ? "ロード済" + editQuant : "未ロード"}`;
    const busy = data.gpu_busy ? " [GPU使用中]" : "";
    const offload = data.offload_mode ? `offload=${data.offload_mode}` : "offload=未確定(初回ロード時に決定)";
    const last = data.last_generation && data.last_generation.mode
      ? ` / 直近: ${data.last_generation.mode} ${data.last_generation.elapsed_s.toFixed(1)}s`
      : "";
    el.textContent = `${loaded} / ${offload} / ${vram}${busy}${last}`;
  } catch (e) {
    el.textContent = "ステータス取得に失敗しました";
  }
}
document.getElementById("status-refresh-btn").addEventListener("click", refreshStatus);
refreshStatus();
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
    alert("解放に失敗しました: " + e);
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
  document.getElementById("gallery-count").textContent = `${gallery.length} 件`;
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
      ["生成時間", item.elapsed_s != null ? `${item.elapsed_s.toFixed(2)} 秒` : "-"],
      ["ピークVRAM", item.peak_vram_gb != null ? `${item.peak_vram_gb.toFixed(2)} GB` : "-"],
      ["steps", item.steps],
      ["cfg", item.cfg],
      ["shift", item.shift != null ? item.shift : "既定"],
      ["seed", item.seed != null ? item.seed : "ランダム"],
      ["Lightning", item.lightning ? "ON" : "OFF"],
    ];
    if (item.strength != null) rows.push(["strength", item.strength]);
    if (item.width) rows.push(["サイズ", `${item.width}x${item.height}`]);
    rows.push(["参照画像枚数", item.num_reference_images]);
    if (item.quant) rows.push(["量子化", item.quant]);
    if (item.edit_transformer_fallback) rows.push(["フォールバック", "2509 fp8"]);
    if (item.lightning_unavailable_reason) rows.push(["注意", item.lightning_unavailable_reason]);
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
    renderGallery();
  } catch (e) {
    showError("edit-error", e.message);
  } finally {
    setFormBusy(form, false);
    refreshStatus();
  }
});
