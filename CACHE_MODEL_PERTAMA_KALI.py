# -*- coding: utf-8 -*-
"""Jalankan skrip ini SEKALI SAJA saat ada internet untuk mengunduh sisa bobot dasar
(text_encoder, tokenizer, vae, scheduler) ke cache Hugging Face lokal agar selanjutnya
100% bisa dijalankan tanpa koneksi internet (offline).
"""

from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

DB_REPO = "madmasyhur/sd-batik-dreambooth"
BASE_REPO = "izzudd/sd-batik-llava"

print("1/4 Mengunduh/memverifikasi UNet & Text Encoder...")
UNet2DConditionModel.from_pretrained(DB_REPO, subfolder="unet")
CLIPTextModel.from_pretrained(DB_REPO, subfolder="text_encoder")
CLIPTokenizer.from_pretrained(DB_REPO, subfolder="tokenizer")

print("2/4 Mengunduh/memverifikasi VAE & DDIM Scheduler...")
AutoencoderKL.from_pretrained(BASE_REPO, subfolder="vae")
DDIMScheduler.from_pretrained(BASE_REPO, subfolder="scheduler")

print("[SELESAI] Seluruh model dasar sudah tersimpan di cache lokal Hugging Face. Anda siap menjalankan generator 100% offline!")
