# Demo Aplikasi CBMIR Citra Medis (Streamlit)

Aplikasi demo temu kembali citra medis berbasis isi (CBMIR) dengan fitur CNN pra-latih ImageNet tanpa dilatih ulang.
Dataset: **BreastMNIST** dan **PneumoniaMNIST** (utama, MedMNIST v2 oleh Yang dkk., 2023 pada versi MedMNIST+ oleh Doerrich dkk., 2025) serta **MRI otak Cheng** (uji tambahan).
Angka pada tab "Hasil percobaan" sama dengan laporan akhir.

Final Project Temu Kembali Citra, Informatika, Universitas Muhammadiyah Malang.
Aplikasi ini purwarupa akademik dan **bukan alat diagnosis medis**.

## 1. Menjalankan aplikasi

Masuk ke folder repositori aplikasi (`aplikasi`), aktifkan lingkungan virtual Python Anda, lalu jalankan:

```powershell
$env:TORCH_HOME = "$PWD\cache_torch"
python -m streamlit run app.py --server.address 127.0.0.1 --server.headless true
```

Buka `http://127.0.0.1:8501` di peramban. Untuk berhenti, tekan `Ctrl + C` di PowerShell.

## 2. Menyiapkan lingkungan Python

```powershell
python -m venv .venv_baru
.\.venv_baru\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 3. Struktur berkas data

```
data/
  laporan/                                               (tabel 3 sampai 7 dari laporan akhir, format CSV - tersedia di repo)
  medmnist/                                              (dikecualikan dari repo; hasil notebook CBMIR_Ekspor_Fitur_MedMNIST.ipynb)
    breastmnist_64.npz, breastmnist_128.npz, pneumoniamnist_64.npz, pneumoniamnist_128.npz
  cache_citra224.npz, fitur_*_asli.npy                   (dikecualikan dari repo; data MRI otak Cheng)
```

## 4. Cara Memperoleh Dataset dan Bobot Model (Setelah Clone)

Berkas dataset besar (`.npz`, `.npy`) dan bobot model (`cache_torch/`) dikecualikan dari repositori GitHub karena ukuran berkasnya melebihi batas GitHub (>100 MB). Setelah melakukan `git clone`:

1. **Bobot model CNN (`cache_torch/`):** bobot pra-latih tidak disimpan di repositori Git. Sebelum memakai mode unggah citra secara luring, jalankan sekali saat terhubung internet:
   ```powershell
   $env:TORCH_HOME = "$PWD\cache_torch"
   python siapkan_bobot.py
   ```
   Setelah itu semua model (`MobileNetV2`, `ResNet50`, `DenseNet121`) bisa dipakai tanpa internet. Mode pilih dari dataset tidak memerlukan pengunduhan bobot baru jika berkas fitur sudah tersedia.
2. **Data MedMNIST (`data/medmnist/`):** buat ulang keempat berkas `.npz` (`breastmnist_64.npz`, `breastmnist_128.npz`, `pneumoniamnist_64.npz`, `pneumoniamnist_128.npz`) dengan menjalankan notebook `CBMIR_Ekspor_Fitur_MedMNIST.ipynb` di Colab atau salin langsung dari penyimpanan bersama tim.
3. **Data MRI otak Cheng (`data/cache_citra224.npz` dan `data/fitur_*_asli.npy`):** unduh dataset sumber Cheng (figshare DOI `10.6084/m9.figshare.1512427.v5`) dan jalankan praproses serta ekstraksi fitur ke 224x224, atau salin arsip siap pakai dari penyimpanan bersama tim.
4. **Berkas tabel laporan (`data/laporan/*.csv`):** sudah disertakan di repositori sehingga aplikasi dan tab "Hasil percobaan" dapat langsung dibuka setelah clone.

## 5. Pengujian cepat

```powershell
$env:TORCH_HOME = "$PWD\cache_torch"
python uji_cepat.py --semua
```

Pengujian memeriksa data Cheng, kesetaraan fitur, fungsi pencarian, fitur MedMNIST terhadap Tabel 6 laporan, dan antarmuka (bagian Cheng & MedMNIST memerlukan berkas data eksternal pada bagian 4).

## 6. Catatan penting

- Pada MedMNIST, galeri adalah data latih dan kueri adalah data uji, sama seperti laporan.
- Pada Cheng, aplikasi memakai semua pasien lain sebagai galeri, sedangkan laporan memakai lima lipatan per pasien. Hasil per kueri di aplikasi adalah peragaan prinsip, bukan angka laporan.
- Kotak centang `"Sembunyikan semua irisan dari pasien yang sama (disarankan)"` memperlihatkan efek kebocoran data antarpasien.
