# Demo Aplikasi CBMIR Citra Medis (Streamlit)

Aplikasi demo temu kembali citra medis berbasis isi (CBMIR) dengan fitur CNN pra-latih ImageNet tanpa dilatih ulang.
Dataset: **BreastMNIST** dan **PneumoniaMNIST** (utama, MedMNIST v2 oleh Yang dkk., 2023 pada versi MedMNIST+ oleh Doerrich dkk., 2025) serta **MRI otak Cheng** (uji tambahan).
Angka pada tab "Hasil percobaan" sama dengan laporan akhir.

Final Project Temu Kembali Citra, Informatika, Universitas Muhammadiyah Malang.
Aplikasi ini purwarupa akademik dan **bukan alat diagnosis medis**.

## Tautan

- Aplikasi online: https://cbmir-citra-medis.streamlit.app
- Kode dan hasil di Codeocean: https://codeocean.com/capsule/0681422/tree/v1 (DOI 10.24433/CO.2099154.v1)

Jika aplikasi sedang sleep karena lama tidak dikunjungi, klik tombol **"Yes, get this app back up!"** lalu tunggu sekitar 3 menit sampai halaman utama muncul.

## Lisensi

Kode memakai lisensi MIT (lihat `LICENSE`). Sumber dan lisensi data ada di `LISENSI_DATA.md`.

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
python -m pip install -r requirements-lokal.txt
```

`requirements.txt` adalah daftar ringkas yang dipakai Streamlit Community Cloud. `requirements-lokal.txt` adalah daftar lengkap versi di komputer lokal.

## 3. Struktur berkas data

Aplikasi hanya membaca folder `data_ringan/`, dan folder ini sudah ikut di repositori (sekitar 0,5 GB). Isinya sama dengan data asli, hanya dipecah dan dikompres.

```
data_ringan/
  cache_citra224.npz                                     (citra, label, dan ID pasien MRI otak Cheng, 224 x 224)
  fitur_MobileNetV2_asli.npy, fitur_ResNet50_asli.npy, fitur_DenseNet121_asli.npy   (fitur galeri MRI otak Cheng)
  medmnist/
    <dataset>_<ukuran>_gambar.npz                        (citra BreastMNIST dan PneumoniaMNIST, ukuran 64 dan 128)
    <dataset>_<ukuran>_fitur_<model>.npz                 (fitur ResNet50 dan DenseNet121, varian citra asli dan CLAHE)
  laporan/
    tabel3 sampai tabel7 dalam format CSV                (tabel dari laporan akhir)
```

Folder `data/` (data asli sebelum dipecah) dan folder `cache_torch/` (bobot model) tidak ikut di repositori.

## 4. Setelah clone

1. **Mode "Pilih dari dataset":** langsung bisa dipakai setelah `git clone` dan pemasangan paket, tanpa data tambahan.
2. **Bobot model CNN (`cache_torch/`):** diperlukan hanya untuk mode unggah citra pada dataset Cheng. Bobot pra-latih tidak disimpan di repositori Git. Jalankan sekali saat terhubung internet:
   ```powershell
   $env:TORCH_HOME = "$PWD\cache_torch"
   python siapkan_bobot.py
   ```
   Setelah itu semua model (`MobileNetV2`, `ResNet50`, `DenseNet121`) bisa dipakai tanpa internet.
3. **Data asli (`data/`):** dibutuhkan hanya oleh `uji_cepat.py` dan tidak ikut di repositori karena ukuran berkasnya melebihi batas GitHub (>100 MB). Data MedMNIST dibuat ulang dengan notebook `CBMIR_Ekspor_Fitur_MedMNIST.ipynb` di Colab. Data MRI otak Cheng diunduh dari figshare (DOI `10.6084/m9.figshare.1512427.v5`), lalu dipraproses dan diekstraksi fiturnya ke 224 x 224.

## 5. Pengujian cepat

```powershell
$env:TORCH_HOME = "$PWD\cache_torch"
python uji_cepat.py --semua
```

Pengujian memeriksa data Cheng, kesetaraan fitur, fungsi pencarian, fitur MedMNIST terhadap Tabel 6 laporan, dan antarmuka. Skrip ini membaca folder `data/`, sehingga hanya bisa dijalankan setelah data asli disiapkan seperti pada bagian 4 nomor 3.

## 6. Catatan penting

- Pada MedMNIST, galeri adalah data latih dan kueri adalah data uji, sama seperti laporan.
- Pada Cheng, aplikasi memakai semua pasien lain sebagai galeri, sedangkan laporan memakai lima lipatan per pasien. Hasil per kueri di aplikasi adalah peragaan prinsip, bukan angka laporan.
- Kotak centang `"Sembunyikan semua irisan dari pasien yang sama (disarankan)"` memperlihatkan efek kebocoran data antarpasien.
