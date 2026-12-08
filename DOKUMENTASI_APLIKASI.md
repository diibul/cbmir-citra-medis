# Dokumentasi Aplikasi CBMIR

## 1. Tujuan aplikasi

Aplikasi ini memperagakan temu kembali citra medis berbasis isi dengan membandingkan fitur citra kueri terhadap fitur citra galeri. Aplikasi memakai model CNN pra-latih ImageNet tanpa melatih ulang model. Aplikasi ini merupakan purwarupa akademik, bukan alat diagnosis medis.

## 2. Ringkasan fitur

- Dataset yang dapat dipilih: PneumoniaMNIST, BreastMNIST, dan MRI otak Cheng.
- Pada MedMNIST tersedia ukuran citra 64 atau 128 piksel, model ResNet50 atau DenseNet121, praproses citra asli atau CLAHE, jarak Cosine atau Euclidean mentah, serta jumlah hasil k antara 3 sampai 10.
- Pada MRI otak Cheng, kueri dapat dipilih dari dataset atau diunggah sebagai citra PNG, JPG, atau JPEG. Untuk kueri yang dipilih dari dataset tersedia kotak centang untuk menyembunyikan irisan dari pasien yang sama. Pengunggahan citra hanya tersedia pada mode Cheng.
- Tab "Hasil percobaan" menampilkan tabel reproduksi, pilihan jarak, CLAHE, dan MRI otak Cheng.
- Tab "Tentang" menjelaskan dataset, metode, keterbatasan, dan pernyataan bahwa aplikasi bukan alat diagnosis medis.

## 3. Struktur folder dan fungsi berkas

- `app.py`: membangun antarmuka Streamlit, memuat data yang diperlukan, menjalankan pencarian, dan menampilkan hasil serta metrik.
- `inti.py`: menyediakan fungsi praproses, ekstraksi fitur, pencarian, pemeringkatan, dan perhitungan metrik.
- `uji_cepat.py`: menjalankan pemeriksaan data, fitur, pencarian, MedMNIST, dan antarmuka Streamlit.
- `siapkan_bobot.py`: memuat bobot pra-latih ketiga model ke folder `cache_torch`; README menyatakan langkah ini memerlukan internet jika bobot belum tersedia.
- `README.md`: berisi petunjuk menjalankan aplikasi, informasi data, bobot model, pengujian, dan catatan metodologi.
- `requirements.txt`: mencantumkan paket dan versi dependensi Python aplikasi yang diselaraskan dengan lingkungan `.venv_baru` (serta catatan pemasangan PyTorch CPU).
- `data/cache_citra224.npz` *(dikecualikan dari GitHub karena >100 MB; disiapkan terpisah)*: menyimpan citra Cheng berukuran 224 x 224, label kelas, ID pasien, dan nama berkas yang dimuat oleh aplikasi.
- `data/fitur_MobileNetV2_asli.npy`, `data/fitur_ResNet50_asli.npy`, dan `data/fitur_DenseNet121_asli.npy` *(dikecualikan dari GitHub; disiapkan terpisah)*: menyimpan fitur galeri Cheng (3.064 baris, dimensi masing-masing 1.280, 2.048, dan 1.024).
- `data/medmnist/*.npz` *(dikecualikan dari GitHub karena sebagian >100 MB; disiapkan terpisah)*: arsip citra dan fitur BreastMNIST (`64`, `128`) serta PneumoniaMNIST (`64`, `128`) dari notebook `CBMIR_Ekspor_Fitur_MedMNIST.ipynb`.
- `data/laporan/tabel3_reproduksi.csv`, `data/laporan/tabel4_selisih.csv`, `data/laporan/tabel5_jarak.csv`, `data/laporan/tabel6_clahe.csv`, dan `data/laporan/tabel7_cheng.csv`: tabel hasil laporan akhir yang disertakan di repositori untuk ditampilkan pada tab hasil percobaan; README menyebut tabel 3 sampai 7 berasal dari laporan akhir.

Bobot model pra-latih di `cache_torch/hub/checkpoints/` (`mobilenet_v2-b0353104.pth`, `resnet50-0676ba61.pth`, dan `densenet121-a639ec97.pth`) dikecualikan dari GitHub dan dapat diunduh ulang menggunakan `siapkan_bobot.py`.

README menyebut dataset MRI otak Cheng berasal dari J. Cheng, "Brain tumor dataset," figshare, 2017, DOI 10.6084/m9.figshare.1512427.v5. BreastMNIST dan PneumoniaMNIST berasal dari MedMNIST v2 (Yang dkk., 2023) pada versi MedMNIST+ (Doerrich dkk., 2025).

## 4. Alur kerja di dalam aplikasi

Pengguna memilih dataset dan pengaturan, lalu memilih citra kueri. Pada MedMNIST, citra uji menjadi kueri dan citra latih menjadi galeri. Pada Cheng, kueri dapat berasal dari koleksi atau dari unggahan; citra unggahan dipraproses menjadi citra abu-abu berukuran 224 x 224 sebelum fitur diekstrak.

Fungsi `peringkat` di `inti.py` mengurutkan citra galeri berdasarkan jarak fitur ke kueri dan mengembalikan indeks serta nilai jarak untuk k hasil teratas. Fungsi ini mendukung cosine dan Euclidean mentah, dengan urutan yang stabil. Aplikasi memakai hasilnya untuk menampilkan citra serupa pada MedMNIST.

Fungsi `metrik_semua` menghitung mAP@5, mMV@5, ACC@1, ACC@3, dan ACC@5 untuk seluruh kueri berdasarkan label kelas galeri dan kueri. Pada MedMNIST, metrik ditampilkan dalam bagian hasil seluruh kueri. Fungsi `cari` membandingkan fitur ternormalisasi dengan kemiripan kosinus, lalu mengambil hasil teratas; fungsi ini dapat mengecualikan indeks kueri dan, bila diminta, semua citra dengan ID pasien yang sama. Aplikasi menggunakan `cari` untuk mode koleksi Cheng dan untuk pencarian dari citra unggahan.

## 5. Data yang dipakai

- Berkas Cheng yang dipakai langsung aplikasi (`cache_citra224.npz` dan tiga berkas fitur `fitur_MobileNetV2_asli.npy`, `fitur_ResNet50_asli.npy`, `fitur_DenseNet121_asli.npy`) serta berkas MedMNIST (`breastmnist_64.npz`, `breastmnist_128.npz`, `pneumoniamnist_64.npz`, `pneumoniamnist_128.npz`) tidak disertakan di repositori GitHub karena ukuran biner melebihi batas GitHub (>100 MB). Lihat `README.md` untuk cara memperoleh atau membangun ulang berkas data tersebut setelah clone.
- Berkas laporan yang dibaca pada tab hasil dan disertakan di repositori: `tabel3_reproduksi.csv`, `tabel4_selisih.csv`, `tabel5_jarak.csv`, `tabel6_clahe.csv`, dan `tabel7_cheng.csv`, semuanya berada di `data/laporan`.

## 6. Cara menjalankan

Jalankan langkah berikut di PowerShell dari direktori repositori aplikasi (`aplikasi`). Perintah Streamlit memakai alamat dan argumen yang digunakan saat pemeriksaan aplikasi.

```powershell
$env:TORCH_HOME = "$PWD\cache_torch"
python -m streamlit run app.py --server.address 127.0.0.1 --server.headless true
```

Buka `http://127.0.0.1:8501` di peramban. Untuk menghentikan aplikasi yang berjalan di terminal, tekan `Ctrl+C`.

## 7. Hasil pengujian

Pengujian dijalankan pada 6 Desember 2026, pukul 17.38.15 sampai 17.38.36 WIB.

```text
MULAI PENGUJIAN CEPAT (uji_cepat.py)
Model yang diuji: ['MobileNetV2', 'ResNet50', 'DenseNet121']
[UJI 1] Citra galeri, distribusi kelas, pasien unik, dimensi fitur, dan normalisasi L2: seluruh pemeriksaan [OK].
[UJI 2] Kesetaraan ekstraksi ulang keenam sampel untuk ketiga model: [OK], kemiripan minimum 1.000000.
[UJI 3] Fungsi pencarian dan penyaringan pasien valid pada keenam sampel.
[UJI 4] Pemeriksaan MedMNIST terhadap Tabel 6, 16 baris:
  - Breast 64px ResNet50 asli: aplikasi 86.36, laporan 86.36 -> OK
  - Breast 64px ResNet50 clahe: aplikasi 80.55, laporan 80.55 -> OK
  - Breast 64px DenseNet121 asli: aplikasi 85.97, laporan 85.97 -> OK
  - Breast 64px DenseNet121 clahe: aplikasi 78.00, laporan 78.00 -> OK
  - Breast 128px ResNet50 asli: aplikasi 85.07, laporan 85.07 -> OK
  - Breast 128px ResNet50 clahe: aplikasi 83.94, laporan 83.94 -> OK
  - Breast 128px DenseNet121 asli: aplikasi 88.10, laporan 88.10 -> OK
  - Breast 128px DenseNet121 clahe: aplikasi 84.56, laporan 84.56 -> OK
  - Pneumonia 64px ResNet50 asli: aplikasi 86.21, laporan 86.21 -> OK
  - Pneumonia 64px ResNet50 clahe: aplikasi 85.60, laporan 85.60 -> OK
  - Pneumonia 64px DenseNet121 asli: aplikasi 87.68, laporan 87.68 -> OK
  - Pneumonia 64px DenseNet121 clahe: aplikasi 84.97, laporan 84.97 -> OK
  - Pneumonia 128px ResNet50 asli: aplikasi 87.63, laporan 87.61 -> OK
  - Pneumonia 128px ResNet50 clahe: aplikasi 87.68, laporan 87.68 -> OK
  - Pneumonia 128px DenseNet121 asli: aplikasi 89.04, laporan 89.04 -> OK
  - Pneumonia 128px DenseNet121 clahe: aplikasi 88.49, laporan 88.49 -> OK
[UJI 5] AppTest Streamlit berjalan tanpa exception pada keadaan bawaan.
UJI SELESAI: LULUS
Seluruh spesifikasi pengujian terpenuhi.
```

Pada 6 Desember 2026 pukul 17.38.53 sampai 17.39.09 WIB, aplikasi dijalankan sebagai proses terpisah. Setelah menunggu 15 detik, pemeriksaan `Invoke-WebRequest` memperoleh kode status HTTP 200. Proses aplikasi yang dijalankan dihentikan setelah pemeriksaan dan pemeriksaan proses berikutnya melaporkan tidak ada proses Streamlit untuk aplikasi ini.

Saat pengujian cepat muncul peringatan berikut, lalu pengujian selesai dengan status lulus:

```text
2026-12-06 17:38:33.945 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
```

## 8. Batasan dan catatan

- Aplikasi adalah purwarupa akademik dan bukan alat diagnosis medis.
- Pada Cheng, galeri aplikasi menggunakan irisan dari semua pasien lain, sedangkan laporan memakai lima lipatan per pasien. Hasil pencarian Cheng pada aplikasi merupakan peragaan prinsip dan bukan angka laporan.
- Mode unggah citra hanya tersedia untuk dataset Cheng.
- Pengujian AppTest tidak melempar exception pada keadaan bawaan. Pemeriksaan HTTP berhasil dengan status 200.

## 9. Pemecahan masalah

- README menyatakan folder `.venv` lama dibuat di komputer lain dan rusak di komputer ini. Gunakan Python dari `.\.venv_baru\Scripts\python.exe`.
- Untuk mode unggah citra pada dataset Cheng secara luring, unduh terlebih dahulu bobot pra-latih (`MobileNetV2`, `ResNet50`, `DenseNet121`) ke `cache_torch/` menggunakan `python siapkan_bobot.py` saat terhubung internet.
- Jika berkas fitur MedMNIST belum tersedia, aplikasi menampilkan pemberitahuan yang meminta pengguna menjalankan notebook `CBMIR_Ekspor_Fitur_MedMNIST.ipynb` di Colab dan menaruh hasilnya di `data/medmnist`.
- Pengujian cepat menampilkan peringatan `missing ScriptRunContext` yang tercatat pada bagian hasil pengujian; teks peringatannya menyatakan bahwa peringatan ini dapat diabaikan saat berjalan dalam bare mode.
