# Ruang Citra / Dark Mode Elevation

Paket **upgrade UI** untuk repository `hamdanhamidiy/ML-194-203`, bukan paket pelatihan atau repository baru. Model, embedding, hasil eksperimen, serta preprocessing asli tetap digunakan.

## Instalasi cepat (untuk repo yang sudah deploy)
1. Cadangkan atau buat branch dari repository asli.
2. Ekstrak ZIP ke akar repo (folder yang berisi `streamlit_app.py`), lalu timpa hanya `streamlit_app.py` dan `.streamlit/config.toml`. Tambahkan folder `assets/`. Jangan hapus `vision.py`, `requirements.txt`, `models/`, `samples/` atau `results/`.
3. Jalankan dengan environment asli: `python -m streamlit run streamlit_app.py`. Jika belum ada dependensi, jalankan `python -m pip install -r requirements.txt` dengan Python 3.12 terlebih dahulu.
4. Uji: Overview → Analisis gambar → pilih Koleksi CIFAKE → spesimen 02 → Jalankan prediksi. Uji spesimen 01 untuk contoh salah klasifikasi. Uji gambar upload `samples/1.jpg` setelah encoder siap. Buka Hasil eksperimen dan Metodologi.
5. Commit dan push perubahan ke branch yang digunakan oleh Streamlit Community Cloud (biasanya main). Pastikan `.streamlit/config.toml` ikut di-commit. Aplikasi biasanya akan redeploy setelah push; lihat log dan ulangi pengujian browser.

## Desain dan motion
- Tema hitam/charcoal dengan aksen lime dan coral, tipografi editorial, ruang putih, layout responsif.
- Video motion 6 detik H.264 MP4 tanpa audio, menggunakan contoh CIFAKE yang dipotong dari Fig. 1 artikel pengguna. Animasi bar dan scan hanya ilustrasi, bukan visualisasi aktivasi asli atau analisis forensik.
- Hero memiliki cursor spotlight dan lingkaran penunjuk, kontrol play/pause, serta dukungan reduced-motion. CSS scroll reveal tersedia pada browser yang mendukung view timeline. Tidak ada script yang menginjeksi DOM parent Streamlit.
- Tidak memerlukan layanan gambar, CDN, atau pustaka animasi eksternal.

## Yang dipertahankan
- `vision.py`: OpenAI CLIP ViT-B/32 visual tower, QuickGELU, preprocessing checkpoint asli.
- `models/clip_svm.joblib` dan `models/selected_model.json`: model final dari eksperimen corrected, StandardScaler dan LinearSVC.
- `samples/features.npy` dan `samples/index.json`: delapan embedding asli. Prediksi dihitung dari classifier ketika tombol ditekan; bukan nilai hardcode.
- `results/hasil_4_skenario_corrected.csv`: semua metrik dibaca dari hasil eksperimen asli.
- Skor keputusan tidak ditampilkan sebagai confidence/probabilitas.

## Batas verifikasi
Sintaks Python diperiksa; aset video dan poster dibuat lokal. Streamlit dan model lengkap belum tersedia di runtime pembuat paket, sehingga inferensi dan integrasi end-to-end di browser belum diuji untuk UI baru. Link deploy lama tidak dapat diakses dari pemeriksa web. Paket ini tidak mengubah repo publik atau Drive otomatis. Uji lokal sebelum demo; unggahan pertama mungkin membutuhkan download bobot sekitar 578 MiB. Koleksi CIFAKE tidak membutuhkan encoder download.
