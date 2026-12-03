# Generator Motif Batik HILTTA — Offline GPU Lokal

Aplikasi sederhana untuk mencoba **prompt asal/bebas** menghasilkan motif batik langsung di komputer Anda memakai GPU lokal (**AMD Radeon RX 6500M via DirectML** atau NVIDIA CUDA) dan berkas *checkpoint* `.pt` lokal.

## Cara Menjalankan (100% Offline setelah Cache Awal)

1. Pastikan *checkpoint* `.pt` hasil unduhan dari Google Drive berada di dalam folder `checkpoints/` (sudah tersedia `hiltta_checkpoint_lengkap_terbaru_4.pt`; jika Anda sudah melatih `hiltta_checkpoint_8_champion.pt` di Colab, cukup unduh dan taruh di folder `checkpoints/`).
2. *(Hanya jika komponen VAE/Text Encoder belum ada di cache lokal)* Jalankan sekali saat tersambung internet:
   ```bat
   .venv_directml\Scripts\python.exe CACHE_MODEL_PERTAMA_KALI.py
   ```
3. Klik ganda **`JALANKAN_LOKAL.bat`** -> browser terbuka otomatis di `http://127.0.0.1:8000` (berjalan penuh secara lokal tanpa internet).
4. Ketik prompt bebas apa saja, klik **Generate Motif Batik**, dan hasilnya otomatis tersimpan di folder `hasil_lokal/` sekaligus bisa diunduh lewat tombol **Download Hasil (PNG)**.

## Catatan untuk GPU 4 GB VRAM (AMD Radeon RX 6500M)
- Menggunakan `torch-directml` (`Python 3.12`) dengan mode `float16` pada U-Net/CLIP, `float32` pada VAE (menghindari *NaN* hitam pada DirectML), serta `attention_slicing("max")` dan `vae_slicing()` agar aman di batas 4 GB VRAM.
- Resolusi bawaan **`384 × 384`** disarankan untuk generasi cepat dan stabil; opsi **`512 × 512`** tetap tersedia untuk detail maksimal.
