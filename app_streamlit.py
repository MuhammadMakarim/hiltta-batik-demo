# -*- coding: utf-8 -*-
"""app_streamlit.py — Antarmuka Streamlit Generasi Motif Batik HILTTA (Offline GPU Lokal)"""

import os
import random

# Import torch sebelum streamlit & diffusers untuk mencegah konflik DLL di Windows
import torch  # noqa: F401
import streamlit as st

import engine_lokal

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

st.set_page_config(
    page_title="Generator Batik HILTTA (GPU Lokal Offline)",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat model & checkpoint ke GPU lokal (sekali saja di awal)...")
def get_engine():
    return engine_lokal.init_engine()


engine = get_engine()

st.title("Generator Motif Batik HILTTA (Lokal Offline)")
st.caption(
    f"Perangkat aktif: **{engine['device_label']}** | "
    f"Checkpoint aktif: **`{engine['active_ckpt']}`**"
)

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    ckpts = engine_lokal.list_checkpoints()
    opsi_ckpt = ckpts + ["__baseline__"]

    def _fmt_ckpt(val: str) -> str:
        return "Baseline DreamBooth (tanpa .pt)" if val == "__baseline__" else val

    active_val = "__baseline__" if engine["active_ckpt"].startswith("Baseline") else engine["active_ckpt"]
    default_idx = opsi_ckpt.index(active_val) if active_val in opsi_ckpt else 0

    chosen_ckpt = st.selectbox(
        "Checkpoint Model (.pt di folder checkpoints/)",
        options=opsi_ckpt,
        index=default_idx,
        format_func=_fmt_ckpt,
    )
    target_label = "Baseline (DreamBooth murni)" if chosen_ckpt == "__baseline__" else chosen_ckpt
    if engine["active_ckpt"] != target_label:
        with st.spinner(f"Memperbarui bobot ke {target_label}..."):
            engine_lokal.switch_checkpoint_inplace(engine, chosen_ckpt)
        st.rerun()

    prompt = st.text_area(
        "Prompt Bebas (Bahasa Indonesia atau Inggris)",
        height=110,
        placeholder="Contoh: Motif batik tugu kota malang dengan warna hijau tua",
    )

    use_mw = st.checkbox(
        "Gunakan Semantic Middleware otomatis (44 kelas batik & warna)",
        value=True,
    )

    c_res, c_step, c_cfg = st.columns(3)
    with c_res:
        res_map = {
            384: "384 × 384 (Rekomendasi 4 GB VRAM)",
            256: "256 × 256 (Cepat — 4 GB VRAM)",
            512: "512 × 512 (Butuh GPU >= 6 GB VRAM)",
        }
        resolution = st.selectbox(
            "Resolusi",
            options=[384, 256, 512],
            index=0,
            format_func=lambda r: res_map[r],
        )
    with c_step:
        steps = st.number_input("Langkah DDIM", min_value=15, max_value=60, value=28, step=1)
    with c_cfg:
        cfg_scale = st.number_input("CFG Scale", min_value=1.0, max_value=15.0, value=8.0, step=0.5)

    if "seed" not in st.session_state:
        st.session_state["seed"] = 42

    c_seed, c_rand = st.columns([3, 1], vertical_alignment="bottom")
    with c_seed:
        seed = st.number_input("Seed", min_value=1, max_value=999999, key="seed", step=1)
    with c_rand:
        if st.button("Acak", use_container_width=True):
            st.session_state["seed"] = random.randint(1, 99999)
            st.rerun()

    run_clicked = st.button("Generate Motif Batik", type="primary", use_container_width=True)

with col_right:
    prog_slot = st.empty()

    if run_clicked:
        if not prompt.strip():
            st.warning("Silakan ketik prompt terlebih dahulu.")
        else:
            prog = prog_slot.progress(0.0, text="Menyiapkan inferensi di GPU lokal...")

            def _on_step(done: int, total: int, elapsed: float):
                pct = int(done * 100 / total)
                prog.progress(done / total, text=f"Langkah DDIM {done}/{total} ({pct}%) — {elapsed:.1f} detik")

            try:
                res = engine_lokal.generate_batik(
                    engine=engine,
                    prompt=prompt,
                    use_middleware=use_mw,
                    resolution=int(resolution),
                    steps=int(steps),
                    cfg_scale=float(cfg_scale),
                    seed=int(seed),
                    progress_cb=_on_step,
                )
                st.session_state["last_result"] = res
                prog_slot.empty()
            except ValueError as err:
                prog_slot.empty()
                st.error(str(err))
            except Exception as err:
                prog_slot.empty()
                st.error(f"Terjadi kesalahan saat generasi: {err}")

    last = st.session_state.get("last_result")
    if last:
        st.image(last["png_bytes"], use_container_width=True)
        st.download_button(
            "Download Hasil (PNG)",
            data=last["png_bytes"],
            file_name=last["saved_file"],
            mime="image/png",
            use_container_width=True,
        )
        tokens = ", ".join(f"{m['token']} ({m['kelas']})" for m in last["detected_motifs"])
        st.caption(
            f"**Waktu:** {last['elapsed_sec']} detik · "
            f"**Tersimpan:** `hasil_lokal/{last['saved_file']}`\n\n"
            f"**Token:** {tokens}\n\n"
            f"**Prompt terkompilasi:** `{last['compiled_prompt']}`"
        )
    else:
        st.info("Hasil generasi batik dari GPU lokal akan muncul di sini.")
