# Ruang Citra
Demo Final Project Pembelajaran Mesin, Informatika UMM · Ahmad Hamdan Hamidiy dan Asfa Ahmad.

## Jalankan di Windows
1. Instal Python 3.12 64-bit. Ekstrak ZIP. Buka folder yang berisi streamlit_app.py dan requirements.txt melalui File Explorer, ketik cmd pada bilah alamat, lalu tekan Enter.
2. Jalankan setiap baris berikut di terminal tersebut.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

3. Buka http://localhost:8501. Untuk menghentikan aplikasi tekan Ctrl+C. Pada penggunaan berikutnya cukup jalankan baris terakhir dari folder yang sama. Di macOS/Linux buat lingkungan dengan python3.12 -m venv .venv lalu gunakan .venv/bin/python sebagai pengganti .venv\Scripts\python.exe.

## Alur demo di kelas
- Pilih **Koleksi uji → 0711 (10).jpg → Jalankan prediksi**. Ini contoh REAL yang dikenali dengan benar. Pilih **0707 (3).jpg** untuk menunjukkan contoh REAL yang diprediksi FAKE. Fitur CLIP untuk delapan spesimen berasal dari cache eksperimen. SVM menghitung prediksi saat tombol ditekan.
- Pilih **Unggah gambar**. Ambil samples/1.jpg untuk mereproduksi contoh pertama lewat jalur penuh, atau pilih foto baru. Mode ini membaca piksel, menjalankan preprocessing OpenCLIP, mengekstrak embedding 512 dimensi, lalu menjalankan StandardScaler dan Linear SVM tersimpan. Gambar baru memakai ukuran masukan encoder sesuai preprocessing proyek. Tidak ada pelatihan ulang.
- Jalankan satu unggahan saat masih terhubung internet sebelum presentasi. Unduhan pertama bobot OpenAI CLIP sekitar 578 MiB. Cache default ada di folder pengguna .cache/ruang-citra/. Koleksi uji dapat berjalan tanpa mengunduh bobot setelah dependensi terpasang.
- Buka **Hasil eksperimen** untuk membandingkan empat skenario dan menjelaskan matriks kebingungan. Pada data uji model terpilih benar pada 3.761 dari 4.000 gambar. Delapan contoh demonstrasi hanya ilustrasi. Tanda skor keputusan menunjukkan sisi batas SVM, bukan probabilitas gambar dibuat AI.

## Deploy ke Streamlit Community Cloud
1. Buat repo GitHub untuk demo, misalnya ruang-citra-cifake. Unggah **isi folder cifake** ke akar repo. Pastikan streamlit_app.py, vision.py, requirements.txt, models/, samples/, results/ dan .streamlit/config.toml muncul di GitHub. Bila folder bertitik terlewat, gunakan Add file → Create new file lalu buat .streamlit/config.toml mengikuti isi ZIP. Jangan unggah .venv, cache encoder, atau arsip dataset.
2. Masuk ke https://share.streamlit.io dengan GitHub. Pilih Create app dan opsi deploy dari GitHub. Beri akses repo bila diminta.
3. Pilih repo, branch yang berisi kode (misalnya main), dan main file path streamlit_app.py. Jika folder cifake ikut diunggah sebagai subfolder, gunakan cifake/streamlit_app.py dan pindahkan .streamlit/config.toml ke akar repo.
4. Di Advanced settings pilih Python 3.12. Klik Deploy dan tunggu instalasi. Gunakan alamat aplikasi yang diberikan Community Cloud.
5. Uji Koleksi uji, unggah samples/1.jpg, lalu buka Hasil eksperimen dari alamat itu. Periksa log aplikasi jika proses instalasi atau unduhan bobot gagal. Saat first run encoder, layanan memerlukan akses keluar ke Hugging Face dan RAM yang cukup. Jika proses dihentikan karena batas memori hosting, gunakan koleksi uji untuk presentasi atau jalankan inferensi gambar baru di laptop.
Dokumentasi resmi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Jejak eksperimen
Model diambil dari FP_ResNet18_CLIP/outputs_corrected/models/clip_svm.joblib. Konfigurasi akhir menggunakan OpenAI ViT-B/32, QuickGELU, label 0 REAL dan 1 FAKE. Demo CPU memakai cabang visual dari checkpoint yang sama. File hasil empat skenario dan versi runtime Colab disertakan di results/. Dependensi CPU untuk demo berbeda dari runtime pelatihan. Manifest cache test cocok dengan urutan, label, nama, dan ukuran file gambar. Prediksi classifier pada 4.000 embedding menghasilkan 3.761 benar. Saat delapan JPEG diproses ulang dengan encoder CPU, seluruh label prediksi cocok dengan hasil yang tersimpan (6 benar, 2 salah). Pengujian ini terbatas pada CIFAKE.

Uji antarmuka melalui Chromium lokal berhasil untuk pemilihan spesimen, halaman hasil, serta unggah samples/1.jpg hingga menampilkan REAL dengan skor keputusan sekitar −2,471. Paket ini belum diterbitkan ke Community Cloud.
