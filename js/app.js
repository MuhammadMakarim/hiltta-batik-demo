// ============================================================================
// app.js — Dual-Mode HILTTA Batik Demo (Live Colab REST API + Offline Showcase)
// Terhubung ke: 03_HILTTA_Generasi_dan_API_Demo.ipynb
// ============================================================================

(function () {
  const DATA = window.HILTTA_DATA;
  const state = {
    apiBase: localStorage.getItem("hiltta_api_url") || "",
    online: false,
    health: null,
    activeTileMode: "1",
    currentImageSrc: DATA.preset_12_jatim[0].image,
    currentMeta: {
      mode: "offline",
      prompt_user: DATA.preset_12_jatim[0].prompt,
      compiled_prompt: "",
      detected_motifs: [
        { kelas: "wagastu", token: "wgsbtk" },
        { kelas: "dayak", token: "dykbtk" },
      ],
      detected_colors: ["vivid red", "vivid turquoise blue"],
      cfg_scale: 8.0,
      steps: 55,
      seed: 631,
      elapsed_sec: "—",
    },
    refMode: "tunggal",
    history: [],
  };

  // --- Client-side mirror of 03_HILTTA dynamic_prompt_middleware ---
  function runMiddlewareClient(teksUser) {
    const teks = (teksUser || "").toLowerCase();
    const terdeteksi = [];
    const seen = new Set();

    for (const item of DATA.pemetaan_galeri) {
      if (teks.includes(item.kw) && !seen.has(item.kelas)) {
        terdeteksi.push(item);
        seen.add(item.kelas);
      }
    }
    if (terdeteksi.length === 0) {
      terdeteksi.push({
        kelas: "wagastu",
        token: DATA.katalog_44["wagastu"] || "wgsbtk",
        desc: DATA.deskripsi_visual_44["wagastu"],
      });
    }

    const warna = [];
    for (const [kw, colEn] of Object.entries(DATA.pemetaan_warna)) {
      if (teks.includes(kw) && !warna.includes(colEn)) {
        warna.push(colEn);
      }
    }
    if (warna.length === 0) {
      warna.push("vibrant traditional batik palette", "high contrast");
    }

    let promptEn = "";
    let selInfo = [];
    if (terdeteksi.length === 1) {
      const m1 = terdeteksi[0];
      promptEn = `a vibrant ${m1.token} ${m1.kelas} batik pattern, large distinct ${m1.desc}, ${warna.join(", ")}, bold clean outlines, elegant flat 2d textile art, high contrast, seamless surface design`;
      selInfo = [{ kelas: m1.kelas, token: m1.token }];
    } else {
      const m1 = terdeteksi[0];
      const m2 = terdeteksi[1];
      promptEn = `a creative fusion of ${m1.token} ${m1.kelas} and ${m2.token} ${m2.kelas} batik pattern, combining distinct ${m1.desc} with ${m2.desc}, ${warna.join(", ")}, bold clean outlines, elegant flat 2d textile art, high contrast, seamless surface design`;
      selInfo = [
        { kelas: m1.kelas, token: m1.token },
        { kelas: m2.kelas, token: m2.token },
      ];
    }
    return { promptEn, selInfo, warna };
  }

  // Find closest pre-generated verified asset for Offline Showcase fallback
  function findBestOfflinePreset(teksUser, selInfo) {
    const lower = (teksUser || "").toLowerCase().trim();
    const exactPreset = DATA.preset_12_jatim.find(
      (p) => p.prompt.toLowerCase() === lower
    );
    if (exactPreset) return { src: exactPreset.image, label: `${exactPreset.kode} (${exactPreset.nama})` };

    const kelasList = selInfo.map((m) => m.kelas.toLowerCase());
    for (const k of kelasList) {
      const klasikMatch = DATA.klasik_12.find((c) => c.motif.toLowerCase().startsWith(k));
      if (klasikMatch && kelasList.length === 1) {
        return { src: klasikMatch.hiltta_image, label: `${klasikMatch.kode} ${klasikMatch.motif} (HILTTA)` };
      }
      const jatimMatch = DATA.preset_12_jatim.find((p) =>
        p.motif_terdeteksi.toLowerCase().includes(k.replace("_", " "))
      );
      if (jatimMatch) {
        return { src: jatimMatch.image, label: `${jatimMatch.kode} (${jatimMatch.motif_terdeteksi})` };
      }
    }
    return {
      src: DATA.preset_12_jatim[0].image,
      label: `${DATA.preset_12_jatim[0].kode} (${DATA.preset_12_jatim[0].motif_terdeteksi})`,
    };
  }

  // --- DOM Helpers ---
  const $ = (id) => document.getElementById(id);

  function setStatusPill(mode, text) {
    const pill = $("api-status-pill");
    pill.className = `status-pill ${mode}`;
    pill.innerHTML = `<span class="dot"></span>${text}`;
  }

  async function checkApiHealth(urlInput) {
    const cleaned = (urlInput || "").trim().replace(/\/+$/, "");
    if (!cleaned) {
      state.online = false;
      state.apiBase = "";
      localStorage.removeItem("hiltta_api_url");
      setStatusPill("offline", "Mode Offline (Showcase Terverifikasi)");
      updateOutputNotice();
      return;
    }

    setStatusPill("connecting", "Menghubungkan ke Colab API...");
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 8000);
      const res = await fetch(`${cleaned}/health`, { signal: ctrl.signal });
      clearTimeout(timer);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const h = await res.json();
      state.online = true;
      state.apiBase = cleaned;
      state.health = h;
      localStorage.setItem("hiltta_api_url", cleaned);
      setStatusPill(
        "online",
        `Terhubung Live (${h.gpu_name || h.device} | ${h.total_classes || 44} Kelas)`
      );
      syncCatalogFromApi(cleaned);
    } catch (err) {
      state.online = false;
      setStatusPill("offline", `Gagal Konek — Mode Offline (${err.message})`);
    }
    updateOutputNotice();
  }

  async function syncCatalogFromApi(baseUrl) {
    try {
      const res = await fetch(`${baseUrl}/catalog`);
      if (!res.ok) return;
      const cat = await res.json();
      if (cat.katalog_44) {
        DATA.katalog_44 = cat.katalog_44;
        populateRefDropdowns();
      }
    } catch (_) {
      /* fallback safely to bundled DATA.katalog_44 */
    }
  }

  function updateMiddlewarePreview() {
    const teks = $("prompt-input").value;
    const { promptEn, selInfo, warna } = runMiddlewareClient(teks);
    $("mw-tokens").innerHTML = selInfo
      .map((m) => `<span class="token-badge">${m.token} (${m.kelas})</span>`)
      .join("");
    $("mw-colors").innerHTML = warna
      .map((c) => `<span class="token-badge color-badge">${c}</span>`)
      .join("");
    $("mw-compiled").textContent = promptEn;
  }

  function updateStageDisplay() {
    const stage = $("output-stage");
    const img = $("output-img");
    img.src = state.currentImageSrc;
    stage.className = "image-stage";
    stage.style.backgroundImage = "none";
    if (state.activeTileMode === "2") {
      stage.classList.add("tiled-2");
      stage.style.backgroundImage = `url("${state.currentImageSrc}")`;
    } else if (state.activeTileMode === "3") {
      stage.classList.add("tiled-3");
      stage.style.backgroundImage = `url("${state.currentImageSrc}")`;
    }

    const meta = state.currentMeta;
    $("meta-tokens").textContent = (meta.detected_motifs || [])
      .map((m) => `${m.token}`)
      .join(" + ") || "—";
    $("meta-params").textContent = `CFG ${String(meta.cfg_scale).replace(".", ",")} | DDIM ${meta.steps} | Seed ${meta.seed}`;
    $("meta-time").textContent =
      meta.mode === "live" ? `${meta.elapsed_sec} detik (GPU Live)` : "Arsip Terverifikasi Ckpt 8";
    $("download-btn").href = state.currentImageSrc;
  }

  function updateOutputNotice() {
    const box = $("output-notice");
    if (state.online && state.currentMeta.mode === "live") {
      box.className = "notice-banner live";
      box.innerHTML = `<strong>Hasil Sintesis Live GPU (${state.health?.gpu_name || "CUDA"}):</strong> Dihasilkan langsung oleh FastAPI <code>POST /generate</code> pada <code>03_HILTTA_Generasi_dan_API_Demo.ipynb</code>.`;
    } else if (state.online) {
      box.className = "notice-banner live";
      box.innerHTML = `<strong>API Colab Aktif:</strong> Klik <strong>Hasilkan Motif Batik</strong> untuk menjalankan inferensi difusi <em>real-time</em> 512×512 di GPU.`;
    } else {
      box.className = "notice-banner";
      box.innerHTML = `<strong>Mode Showcase Offline:</strong> Menampilkan citra terverifikasi hasil eksperimen <em>Checkpoint 8</em>. Untuk generasi prompt kustom waktu-nyata, jalankan Sel 5 di <code>03_HILTTA_Generasi_dan_API_Demo.ipynb</code> lalu tempel URL Cloudflare ke bilah atas.`;
    }
  }

  function pushHistory(src, label, meta) {
    state.history.unshift({ src, label, meta });
    if (state.history.length > 10) state.history.pop();
    const strip = $("history-strip");
    strip.innerHTML = state.history
      .map(
        (h, i) => `
      <div class="hist-item" data-idx="${i}" title="${h.label}">
        <img src="${h.src}" alt="${h.label}">
        <span>${h.label}</span>
      </div>`
      )
      .join("");
    strip.querySelectorAll(".hist-item").forEach((el) => {
      el.addEventListener("click", () => {
        const picked = state.history[Number(el.dataset.idx)];
        state.currentImageSrc = picked.src;
        state.currentMeta = picked.meta;
        updateStageDisplay();
        updateOutputNotice();
      });
    });
  }

  async function runGeneration(promptText) {
    const cfg = parseFloat($("cfg-range").value);
    const steps = parseInt($("steps-range").value, 10);
    const seed = parseInt($("seed-input").value || "42", 10);
    const neg = $("neg-input").value.trim() || DATA.negative_prompt_clean;
    const btn = $("generate-btn");

    btn.disabled = true;
    btn.textContent = state.online ? "Menjalankan Difusi GPU..." : "Memuat Pratinjau...";

    try {
      if (state.online && state.apiBase) {
        const res = await fetch(`${state.apiBase}/generate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt: promptText,
            cfg_scale: cfg,
            steps,
            seed,
            negative_prompt: neg,
          }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const payload = await res.json();
        const dataUrl = `data:image/png;base64,${payload.image_base64}`;
        state.currentImageSrc = dataUrl;
        state.currentMeta = { mode: "live", ...payload };
        const lbl = (payload.detected_motifs || []).map((m) => m.kelas).join(" + ") || "Live";
        pushHistory(dataUrl, lbl, state.currentMeta);
      } else {
        const mw = runMiddlewareClient(promptText);
        const match = findBestOfflinePreset(promptText, mw.selInfo);
        state.currentImageSrc = match.src;
        state.currentMeta = {
          mode: "offline",
          prompt_user: promptText,
          compiled_prompt: mw.promptEn,
          detected_motifs: mw.selInfo,
          detected_colors: mw.warna,
          cfg_scale: cfg,
          steps,
          seed,
          elapsed_sec: "Arsip",
        };
        pushHistory(match.src, match.label, state.currentMeta);
      }
      updateStageDisplay();
      updateOutputNotice();
    } catch (err) {
      alert(`Gagal memanggil endpoint /generate (${err.message}). Pastikan sel FastAPI Colab masih berjalan.`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Hasilkan Motif Batik";
    }
  }

  // --- Reference Builder (Tab 2: 44 Classes) ---
  function getGroupedClasses() {
    const jatimOpts = DATA.galeri_24_jatim.map((g) => ({
      kelas: g,
      token: DATA.katalog_44[g],
      grup: "Galeri Jawa Timur",
    }));
    const klasikOpts = DATA.klasik_20.map((k) => ({
      kelas: k,
      token: DATA.katalog_44[k],
      grup: "Motif Klasik Nusantara",
    }));
    return { jatimOpts, klasikOpts };
  }

  function populateRefDropdowns() {
    const { jatimOpts, klasikOpts } = getGroupedClasses();
    const buildOptions = () => `
      <optgroup label="24 Galeri Batik Jawa Timur (Adaptasi HILTTA)">
        ${jatimOpts.map((o) => `<option value="${o.kelas}">${o.kelas.replace(/_/g, " ")} [${o.token}]</option>`).join("")}
      </optgroup>
      <optgroup label="20 Motif Batik Klasik Nusantara (DreamBooth Baseline)">
        ${klasikOpts.map((o) => `<option value="${o.kelas}">${o.kelas.replace(/_/g, " ")} [${o.token}]</option>`).join("")}
      </optgroup>
    `;
    $("ref-motif-1").innerHTML = buildOptions();
    $("ref-motif-2").innerHTML = buildOptions();
    $("ref-motif-1").value = "soendari";
    $("ref-motif-2").value = "dayak";
    updateRefPromptPreview();
  }

  function updateRefPromptPreview() {
    const k1 = $("ref-motif-1").value;
    const t1 = DATA.katalog_44[k1] || "";
    const d1 = DATA.deskripsi_visual_44[k1] || k1;
    const warna = $("ref-color").value;
    const showSecond = state.refMode === "fusi";
    $("ref-motif-2-wrap").style.display = showSecond ? "block" : "none";

    if (!showSecond) {
      $("ref-assembled-prompt").value = `${k1.replace(/_/g, " ")}, ${d1}, warna ${warna}`;
      $("ref-token-info").innerHTML = `<span class="token-badge">${t1} (${k1})</span>`;
    } else {
      const k2 = $("ref-motif-2").value;
      const t2 = DATA.katalog_44[k2] || "";
      const d2 = DATA.deskripsi_visual_44[k2] || k2;
      $("ref-assembled-prompt").value = `${k1.replace(/_/g, " ")} berpadu ${k2.replace(/_/g, " ")} warna ${warna}`;
      $("ref-token-info").innerHTML = `<span class="token-badge">${t1} (${k1})</span> <span class="token-badge">${t2} (${k2})</span>`;
    }
  }

  // --- Render Galleries (Tab 3 & Tab 4) ---
  function renderJatimGallery() {
    const wrap = $("jatim-gallery-grid");
    wrap.innerHTML = DATA.preset_12_jatim
      .map(
        (p) => `
      <article class="motif-card">
        <div class="thumb-wrap">
          <img src="${p.image}" alt="${p.nama}" data-zoom-src="${p.image}" data-zoom-title="${p.kode} — ${p.nama}">
          <span class="badge-code">${p.kode}</span>
        </div>
        <div class="card-body">
          <h3>${p.nama}</h3>
          <p class="desc"><strong>Fusi terdeteksi:</strong> ${p.motif_terdeteksi} (<code>${p.token_hiltta}</code>)<br>${p.prompt}</p>
          <div class="stat-row">
            <span>CLIP: <strong>${String(p.clip.toFixed(1)).replace(".", ",")}%</strong></span>
            <span>MSE: <strong>${String(p.mse.toFixed(4)).replace(".", ",")}</strong></span>
          </div>
          <div style="display:flex; gap:8px; margin-top:8px;">
            <button class="btn btn-primary btn-sm use-preset-btn" data-kode="${p.kode}" style="flex:1;">Bawa ke Generator</button>
          </div>
        </div>
      </article>`
      )
      .join("");

    wrap.querySelectorAll(".use-preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const picked = DATA.preset_12_jatim.find((x) => x.kode === btn.dataset.kode);
        activateTab("tab-generator");
        $("prompt-input").value = picked.prompt;
        updateMiddlewarePreview();
        state.currentImageSrc = picked.image;
        const mw = runMiddlewareClient(picked.prompt);
        state.currentMeta = {
          mode: "offline",
          prompt_user: picked.prompt,
          compiled_prompt: mw.promptEn,
          detected_motifs: mw.selInfo,
          detected_colors: mw.warna,
          cfg_scale: 8.0,
          steps: 55,
          seed: 631,
          elapsed_sec: "Arsip",
        };
        updateStageDisplay();
        updateOutputNotice();
      });
    });
  }

  function renderKlasikGallery(filterSlice = "ALL") {
    const wrap = $("klasik-pair-grid");
    const items =
      filterSlice === "ALL"
        ? DATA.klasik_12
        : DATA.klasik_12.filter((k) => k.slice === filterSlice);

    wrap.innerHTML = items
      .map(
        (k) => `
      <article class="motif-card">
        <div class="pair-imgs">
          <figure>
            <img src="${k.gt_image}" alt="${k.motif} GT" data-zoom-src="${k.gt_image}" data-zoom-title="${k.kode} ${k.motif} — Ground Truth">
            <figcaption>Asli (Ground Truth)</figcaption>
          </figure>
          <figure>
            <img src="${k.hiltta_image}" alt="${k.motif} HILTTA" data-zoom-src="${k.hiltta_image}" data-zoom-title="${k.kode} ${k.motif} — Generasi HILTTA">
            <figcaption>Generasi HILTTA (Ckpt 8)</figcaption>
          </figure>
        </div>
        <div class="card-body">
          <h3>${k.kode} — ${k.motif} (<code>${k.token}</code>)</h3>
          <p class="desc">${k.asal} · <em>${k.slice}</em><br>Elemen paling rentan melunak: ${k.elemen_tereduksi} (${String(k.hilang_isen.toFixed(1)).replace(".", ",")}%).</p>
          <div class="stat-row">
            <span>Retensi Fitur: <strong>${String(k.ret_fitur.toFixed(1)).replace(".", ",")}%</strong></span>
            <span>Retensi Isen: <strong>${String(k.ret_isen.toFixed(1)).replace(".", ",")}%</strong></span>
            <span>CLIP: <strong>${String(k.clip.toFixed(1)).replace(".", ",")}%</strong></span>
          </div>
        </div>
      </article>`
      )
      .join("");
  }

  function activateTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === tabId));
  }

  function openLightbox(src, title) {
    $("lightbox-img").src = src;
    $("lightbox-title").textContent = title || "Pratinjau Detail Motif Batik";
    $("lightbox-modal").classList.add("open");
  }

  // --- Initialization ---
  document.addEventListener("DOMContentLoaded", () => {
    // 1. Preset chips P01-P12
    const chipWrap = $("preset-chips");
    chipWrap.innerHTML = DATA.preset_12_jatim
      .map(
        (p, idx) =>
          `<button type="button" class="chip ${idx === 0 ? "active" : ""}" data-kode="${p.kode}">${p.kode}: ${p.motif_pendek}</button>`
      )
      .join("");
    chipWrap.querySelectorAll(".chip").forEach((ch) => {
      ch.addEventListener("click", () => {
        chipWrap.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
        ch.classList.add("active");
        const picked = DATA.preset_12_jatim.find((p) => p.kode === ch.dataset.kode);
        $("prompt-input").value = picked.prompt;
        updateMiddlewarePreview();
        if (!state.online) {
          state.currentImageSrc = picked.image;
          const mw = runMiddlewareClient(picked.prompt);
          state.currentMeta = {
            ...state.currentMeta,
            mode: "offline",
            prompt_user: picked.prompt,
            compiled_prompt: mw.promptEn,
            detected_motifs: mw.selInfo,
            detected_colors: mw.warna,
          };
          updateStageDisplay();
        }
      });
    });

    $("prompt-input").value = DATA.preset_12_jatim[0].prompt;
    $("neg-input").value = DATA.negative_prompt_clean;
    updateMiddlewarePreview();

    $("prompt-input").addEventListener("input", updateMiddlewarePreview);
    $("cfg-range").addEventListener("input", (e) => {
      $("cfg-val").textContent = e.target.value.replace(".", ",");
    });
    $("steps-range").addEventListener("input", (e) => {
      $("steps-val").textContent = e.target.value;
    });
    $("rand-seed-btn").addEventListener("click", () => {
      $("seed-input").value = Math.floor(Math.random() * 9999) + 1;
    });
    $("generate-btn").addEventListener("click", () => runGeneration($("prompt-input").value));

    // Tile viewer controls
    document.querySelectorAll(".tile-btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll(".tile-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.activeTileMode = b.dataset.tile;
        updateStageDisplay();
      });
    });

    // Tabs navigation
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => activateTab(b.dataset.tab));
    });

    // Reference builder events
    populateRefDropdowns();
    document.querySelectorAll('input[name="ref-mode"]').forEach((r) => {
      r.addEventListener("change", (e) => {
        state.refMode = e.target.value;
        updateRefPromptPreview();
      });
    });
    ["ref-motif-1", "ref-motif-2", "ref-color"].forEach((id) => {
      $(id).addEventListener("change", updateRefPromptPreview);
    });
    $("ref-generate-btn").addEventListener("click", () => {
      const assembled = $("ref-assembled-prompt").value;
      $("prompt-input").value = assembled;
      updateMiddlewarePreview();
      activateTab("tab-generator");
      runGeneration(assembled);
    });

    // Render galleries
    renderJatimGallery();
    renderKlasikGallery("ALL");
    document.querySelectorAll(".slice-filter-btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll(".slice-filter-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        renderKlasikGallery(b.dataset.slice);
      });
    });

    // Lightbox delegation
    document.body.addEventListener("click", (e) => {
      const img = e.target.closest("img[data-zoom-src]");
      if (img) {
        openLightbox(img.dataset.zoomSrc, img.dataset.zoomTitle);
      } else if (e.target.id === "output-stage" || e.target.id === "output-img") {
        openLightbox(state.currentImageSrc, state.currentMeta.prompt_user);
      }
    });
    $("lightbox-close").addEventListener("click", () => $("lightbox-modal").classList.remove("open"));
    $("lightbox-modal").addEventListener("click", (e) => {
      if (e.target.id === "lightbox-modal") $("lightbox-modal").classList.remove("open");
    });

    // API Connect
    $("api-url-input").value = state.apiBase;
    $("connect-api-btn").addEventListener("click", () => checkApiHealth($("api-url-input").value));
    if (state.apiBase) {
      checkApiHealth(state.apiBase);
    }

    updateStageDisplay();
    updateOutputNotice();
  });
})();
