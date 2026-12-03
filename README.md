# Generator Motif Batik HILTTA — Streamlit Offline GPU Lokal

Aplikasi Streamlit sederhana untuk mencoba **prompt asal/bebas** menghasilkan motif batik langsung di komputer Anda memakai GPU lokal (**AMD Radeon RX 6500M via DirectML** atau NVIDIA CUDA) dan berkas *checkpoint* `.pt` lokal dengan *progress bar* per langkah DDIM.

## Cara Menjalankan (100% Offline setelah Cache Awal)

1. Pastikan *checkpoint* `.pt` hasil unduhan dari Google Drive berada di dalam folder `checkpoints/` (sudah tersedia `hiltta_checkpoint_lengkap_terbaru_4.pt`; jika Anda sudah melatih `hiltta_checkpoint_8_champion.pt` di Colab, cukup unduh dan taruh di folder `checkpoints/`).
2. *(Hanya jika komponen VAE/Text Encoder belum ada di cache lokal)* Jalankan sekali saat tersambung internet:
   ```bat
   .venv_directml\Scripts\python.exe CACHE_MODEL_PERTAMA_KALI.py
   ```
3. Klik ganda **`JALANKAN_LOKAL.bat`** atau jalankan dari PowerShell:
   ```powershell
   cd "C:\Penyimpanan Utama\Desktop\Skripsi\Demo_HTML_Generasi_Batik_HILTTA"
   .\.venv_directml\Scripts\python.exe -m streamlit run app_streamlit.py
   ```
   Browser akan terbuka otomatis di `http://localhost:8501` secara lokal tanpa internet.
4. Ketik prompt bebas apa saja, klik **Generate Motif Batik**, pantau *progress bar* per langkah, dan hasilnya otomatis tersimpan di folder `hasil_lokal/` sekaligus bisa diunduh lewat tombol **Download Hasil (PNG)**.

## Catatan untuk GPU 4 GB VRAM (AMD Radeon RX 6500M)
- Menggunakan `torch-directml` (`Python 3.12`) dengan U-Net `float16` pada GPU DirectML memakai `SlicedAttnProcessor(slice_size=1)` dan `chunk_feed_forward(chunk_size=4)`, sedangkan CLIP Text Encoder & VAE dijalankan dalam `float32` di CPU dengan *streaming loader* non-`mmap` (menghindari *crash* `0xC0000005` / `os error 1455` serta *NaN* hitam pada DirectML).
- Pergantian *checkpoint* dilakukan secara *in-place* (hanya memperbarui bobot `attn2` tanpa memuat ulang VRAM GPU).
- Resolusi **`384 × 384`** (rekomendasi) dan **`256 × 256`** (cepat) telah terverifikasi stabil pada GPU 4 GB VRAM AMD Radeon RX 6500M; opsi **`512 × 512`** membutuhkan GPU dengan VRAM ≥ 6 GB.
