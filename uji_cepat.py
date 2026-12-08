import argparse
from pathlib import Path
import sys
import numpy as np
import torch

import pandas as pd

from inti import NAMA_KELAS, MODEL_NAMA, buat_model, ekstrak, cari, metrik_semua

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def main():
    parser = argparse.ArgumentParser(description="Pengujian Cepat Sistem CBMIR")
    parser.add_argument(
        "--semua",
        action="store_true",
        help="Uji ketiga model (MobileNetV2, ResNet50, DenseNet121). Bawaan hanya MobileNetV2."
    )
    args = parser.parse_args()

    model_uji = MODEL_NAMA if args.semua else ["MobileNetV2"]
    dimensi_harapan = {"MobileNetV2": 1280, "ResNet50": 2048, "DenseNet121": 1024}

    kegagalan = []
    print("=" * 60)
    print("MULAI PENGUJIAN CEPAT (uji_cepat.py)")
    print(f"Model yang diuji: {model_uji}")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. PENGUJIAN BENTUK DAN ISI DATA
    # ---------------------------------------------------------
    print("\n[UJI 1] Memeriksa bentuk dan isi data...")
    path_cache = DATA_DIR / "cache_citra224.npz"
    if not path_cache.exists():
        kegagalan.append("Berkas cache_citra224.npz tidak ditemukan di folder data!")
        print(f"GAGAL: {kegagalan[-1]}")
        sys.exit(1)

    c = np.load(path_cache)
    imgs = c["imgs"]
    y = c["y"]
    pid = c["pid"]

    # Validasi bentuk citra
    if imgs.shape != (3064, 224, 224) or imgs.dtype != np.uint8:
        msg = f"Bentuk/tipe citra tidak sesuai harapan: shape={imgs.shape}, dtype={imgs.dtype}"
        kegagalan.append(msg)
        print(f"  - [GAGAL] {msg}")
    else:
        print(f"  - [OK] Citra galeri: {imgs.shape}, tipe {imgs.dtype}")

    # Validasi jumlah kelas
    jml_meningioma = int(np.sum(y == 0))
    jml_glioma = int(np.sum(y == 1))
    jml_hipofisis = int(np.sum(y == 2))
    if jml_meningioma != 708 or jml_glioma != 1426 or jml_hipofisis != 930:
        msg = f"Jumlah per kelas tidak sesuai harapan: 0={jml_meningioma} (harapan 708), 1={jml_glioma} (harapan 1426), 2={jml_hipofisis} (harapan 930)"
        kegagalan.append(msg)
        print(f"  - [GAGAL] {msg}")
    else:
        print(f"  - [OK] Distribusi kelas: meningioma={jml_meningioma}, glioma={jml_glioma}, hipofisis={jml_hipofisis}")

    # Validasi pasien unik
    jml_pasien = len(np.unique(pid))
    if jml_pasien != 233:
        msg = f"Jumlah pasien unik tidak sesuai harapan: {jml_pasien} (harapan 233)"
        kegagalan.append(msg)
        print(f"  - [GAGAL] {msg}")
    else:
        print(f"  - [OK] Pasien unik: {jml_pasien}")

    # Validasi fitur dan normalisasi L2
    fitur_dict = {}
    for m in model_uji:
        path_fitur = DATA_DIR / f"fitur_{m}_asli.npy"
        if not path_fitur.exists():
            msg = f"Berkas fitur {path_fitur.name} tidak ditemukan!"
            kegagalan.append(msg)
            print(f"  - [GAGAL] {msg}")
            continue

        f = np.load(path_fitur)
        fitur_dict[m] = f
        dim_exp = dimensi_harapan[m]
        if f.shape != (3064, dim_exp):
            msg = f"Dimensi fitur {m} tidak sesuai harapan: {f.shape} (harapan {(3064, dim_exp)})"
            kegagalan.append(msg)
            print(f"  - [GAGAL] {msg}")
        else:
            print(f"  - [OK] Dimensi fitur {m}: {f.shape}")

        norma = np.linalg.norm(f, axis=1)
        penyimpangan_l2 = np.max(np.abs(norma - 1.0))
        if penyimpangan_l2 > 1e-4:
            msg = f"Fitur {m} tidak ternormalisasi L2 dengan baik: penyimpangan maks = {penyimpangan_l2:.6e}"
            kegagalan.append(msg)
            print(f"  - [GAGAL] {msg}")
        else:
            print(f"  - [OK] Normalisasi L2 fitur {m}: valid (penyimpangan maks = {penyimpangan_l2:.2e})")

    # ---------------------------------------------------------
    # 2. KESETARAAN DENGAN PERCOBAAN (EKSTRAKSI ULANG 6 INDEKS)
    # ---------------------------------------------------------
    print("\n[UJI 2] Menguji kesetaraan dengan percobaan (6 sampel indeks, numpy seed 42)...")
    np.random.seed(42)
    indeks_uji = []
    for c_id in [0, 1, 2]:
        idx_c = np.where(y == c_id)[0]
        terpilih = np.random.choice(idx_c, size=2, replace=False)
        indeks_uji.extend(terpilih.tolist())

    print(f"  - Indeks sampel terpilih (2 per kelas): {indeks_uji}")

    for m in model_uji:
        if m not in fitur_dict:
            continue
        print(f"  - Ekstraksi ulang model {m} pada CPU...")
        model_obj = buat_model(m, pretrained=True)
        f_ulang = ekstrak(model_obj, imgs[indeks_uji])

        # Kemiripan kosinus dengan fitur tersimpan
        f_simpanan = fitur_dict[m][indeks_uji]
        sims = np.sum(f_ulang * f_simpanan, axis=1)

        print(f"  - Nilai kemiripan kosinus tiap indeks ({m}):")
        for i_idx, idx_val in enumerate(indeks_uji):
            print(f"      Indeks {idx_val} (Kelas {NAMA_KELAS[y[idx_val]]}): kemiripan = {sims[i_idx]:.6f}")

        min_sim = float(np.min(sims))
        print(f"  - Kemiripan kosinus minimum ({m}): {min_sim:.6f}")
        if min_sim < 0.999:
            msg = f"Kemiripan fitur ekstraksi ulang {m} berada di bawah ambang: min = {min_sim:.6f} < 0.999"
            kegagalan.append(msg)
            print(f"  - [GAGAL] {msg}")
        else:
            print(f"  - [OK] Uji kesetaraan fitur {m}: LULUS (min kemiripan = {min_sim:.6f} >= 0.999)")

    # ---------------------------------------------------------
    # 3. PENGUJIAN PENCARIAN DENGAN PENYARINGAN PASIEN & INDEKS
    # ---------------------------------------------------------
    print("\n[UJI 3] Menguji fungsi pencarian dengan penyaringan pasien (Cheng)...")
    m_utama = "MobileNetV2"
    G_utama = fitur_dict.get(m_utama)
    if G_utama is not None:
        for idx_kueri in indeks_uji:
            pid_kueri = pid[idx_kueri]
            kelas_kueri = NAMA_KELAS[y[idx_kueri]]
            urut, sim = cari(
                q=G_utama[idx_kueri],
                G=G_utama,
                pid=pid,
                k=5,
                kecualikan_indeks=idx_kueri,
                kecualikan_pasien=pid_kueri
            )

            # Validasi kueri tidak ada di hasil
            if idx_kueri in urut:
                msg = f"Kueri indeks {idx_kueri} muncul di hasil pencarian!"
                kegagalan.append(msg)
                print(f"  - [GAGAL] {msg}")

            # Validasi tidak ada irisan dari pasien yang sama
            pasien_hasil = pid[urut]
            if np.any(pasien_hasil == pid_kueri):
                msg = f"Ditemukan irisan dari pasien kueri ({pid_kueri}) pada hasil pencarian kueri indeks {idx_kueri}!"
                kegagalan.append(msg)
                print(f"  - [GAGAL] {msg}")

            kelas_hasil = [NAMA_KELAS[y[u]] for u in urut]
            print(f"  - Kueri {idx_kueri} ({kelas_kueri}, Pasien {pid_kueri}) -> Hasil Top-5 Kelas: {kelas_hasil}")

        print("  - [OK] Fungsi pencarian dan penyaringan pasien valid pada keenam sampel.")

    # ---------------------------------------------------------
    # 4. FITUR MEDMNIST: mAP@5 (cosine) HARUS SAMA DENGAN TABEL 6 LAPORAN
    # ---------------------------------------------------------
    print("\n[UJI 4] Memeriksa fitur MedMNIST terhadap Tabel 6 laporan (toleransi 0,05 poin)...")
    t6 = pd.read_csv(DATA_DIR / "laporan" / "tabel6_clahe.csv", dtype=str)
    diperiksa, terlewat = 0, 0
    for _, r in t6.iterrows():
        flag = "breastmnist" if r["Dataset"] == "Breast" else "pneumoniamnist"
        ukuran = int(r["Ukuran (piksel)"])
        path_med = DATA_DIR / "medmnist" / f"{flag}_{ukuran}.npz"
        if not path_med.exists():
            terlewat += 1
            continue
        z = np.load(path_med)
        for varian, kolom in [("asli", "Asli"), ("clahe", "CLAHE")]:
            m = metrik_semua(z[f"fg__{r['Model']}__{varian}"], z[f"fq__{r['Model']}__{varian}"],
                             z["y_g"], z["y_q"], "cosine")["mAP@5"]
            acuan = float(r[kolom].replace(",", "."))
            diperiksa += 1
            ok = abs(m - acuan) <= 0.05
            print(f"  - {r['Dataset']} {ukuran}px {r['Model']} {varian}: aplikasi {m:.2f}, laporan {acuan:.2f} -> {'OK' if ok else 'BEDA'}")
            if not ok:
                kegagalan.append(f"mAP@5 {flag} {ukuran} {r['Model']} {varian}: {m:.2f} vs laporan {acuan:.2f}")
    if diperiksa == 0:
        print("  - [LEWAT] Berkas data/medmnist belum ada, bagian ini dilewati.")
    elif terlewat:
        print(f"  - [PERINGATAN] {terlewat} baris tabel dilewati karena berkasnya tidak ada.")

    # ---------------------------------------------------------
    # 5. PENGUJIAN ANTARMUKA STREAMLIT MENGGUNAKAN APPTEST
    # ---------------------------------------------------------
    print("\n[UJI 5] Menguji antarmuka Streamlit (AppTest)...")
    try:
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=60)
        at.run()

        if at.exception:
            msg = f"AppTest menghasilkan exception: {at.exception}"
            kegagalan.append(msg)
            print(f"  - [GAGAL] {msg}")
        else:
            print("  - [OK] AppTest Streamlit berjalan tanpa exception pada keadaan bawaan.")
    except Exception as e:
        msg = f"Eksekusi AppTest gagal dijalankan: {e}"
        kegagalan.append(msg)
        print(f"  - [GAGAL] {msg}")

    # ---------------------------------------------------------
    # KESIMPULAN AKHIR
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    if len(kegagalan) == 0:
        print("UJI SELESAI: LULUS")
        print("Seluruh spesifikasi pengujian terpenuhi.")
    else:
        print("UJI SELESAI: GAGAL")
        print("Rincian kegagalan:")
        for k in kegagalan:
            print(f"  - {k}")
    print("=" * 60)

    if len(kegagalan) > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
