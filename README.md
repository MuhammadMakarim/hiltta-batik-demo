# Demo HTML Generasi Batik HILTTA (Dual-Mode)

Antarmuka web statis berbasis HTML5/CSS3/JavaScript murni untuk mendemonstrasikan generasi pola batik Jawa Timur dan audit retensi motif klasik Nusantara dari model **HILTTA Champion Checkpoint 8** ($\lambda = 1,0$, $\tau_g = 50\%$, `min_per_galeri = 9`, `CFG = 8,0`).

## Dua Mode Operasi

1. **Mode Offline (*Showcase & Wawancara Pakar*)**
   - Buka `index.html` langsung di browser (tanpa server atau GPU lokal).
   - Menampilkan pratinjau terverifikasi untuk 12 *prompt* fusi Jawa Timur (`P01–P12`, CLIP rerata `86,07%`) serta 12 pasangan *Ground Truth vs HILTTA* motif klasik *held-out* (`K01–K12`, retensi `88,40%`).
2. **Mode Live (*Terhubung ke Google Colab GPU*)**
   - Jalankan Sel 1–5 pada notebook `03_HILTTA_Generasi_dan_API_Demo.ipynb` di Google Colab.
   - Salin URL HTTPS Cloudflare Quick Tunnel (`https://xxxx.trycloudflare.com`) yang muncul di log Colab, lalu tempel pada bilah **Hubungkan API** di bagian kanan atas halaman web.
   - Halaman akan memanggil endpoint `GET /health`, `GET /catalog`, dan `POST /generate` secara langsung ke GPU Tesla T4.

## Struktur Berkas
- `index.html` — Antarmuka utama 4 tab (*Generator Deskriptif*, *Perakit Referensi 44 Motif*, *Galeri 12 Prompt Jatim*, *Audit 12 Motif Klasik*)
- `css/style.css` — Tata letak responsif bernuansa batik (indigo, sogan, krem)
- `js/catalog_data.js` — Kamus 44 kelas kanonikal, *middleware* kata kunci/warna, & data metrik terverifikasi
- `js/app.js` — Logika *Dual-Mode* API + simulator pratinjau kain seamless `2×2` & `3×3`
- `assets/motifs/` — Citra satuan PNG hasil *Checkpoint 8*

---
Muhammad Makarim (225150207111122) · Fakultas Ilmu Komputer Universitas Brawijaya
