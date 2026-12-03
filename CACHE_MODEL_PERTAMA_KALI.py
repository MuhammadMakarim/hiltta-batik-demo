# -*- coding: utf-8 -*-
"""Jalankan skrip ini SEKALI SAJA saat ada internet untuk mengunduh bobot dasar
(unet, text_encoder, tokenizer, vae, scheduler) ke cache Hugging Face lokal
menggunakan snapshot_download (hemat RAM) agar selanjutnya 100% offline.
"""

import os
import sys
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from huggingface_hub import snapshot_download

DB_REPO = "madmasyhur/sd-batik-dreambooth"
BASE_REPO = "izzudd/sd-batik-llava"

print("1/2 Mengunduh/memverifikasi cache DreamBooth (unet, text_encoder, tokenizer)...", flush=True)
p1 = snapshot_download(
    DB_REPO,
    allow_patterns=["training_state.json", "unet/*", "text_encoder/*", "tokenizer/*"],
)
print("    OK:", p1, flush=True)

print("2/2 Mengunduh/memverifikasi cache VAE & Scheduler...", flush=True)
p2 = snapshot_download(
    BASE_REPO,
    allow_patterns=["vae/*", "scheduler/*"],
)
print("    OK:", p2, flush=True)
print("[SELESAI] Seluruh file model dasar sudah lengkap di cache lokal Hugging Face. Siap 100% offline!", flush=True)
sys.stdout.flush()
