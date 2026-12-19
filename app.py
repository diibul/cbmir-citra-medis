from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from inti import (UKURAN, NAMA_KELAS, MODEL_NAMA, MEDMNIST, praproses_unggahan, buat_model, ekstrak, cari,
                  ap_at_k, peringkat, metrik_semua)

st.set_page_config(page_title="Demo CBMIR Citra Medis", page_icon="🧠", layout="wide")

# Data yang dipakai aplikasi ada di folder data_ringan (isinya sama persis dengan folder data, hanya dipecah dan dikompres).
DATA_DIR = Path(__file__).resolve().parent / "data_ringan"
MED_DIR = DATA_DIR / "medmnist"
LAP_DIR = DATA_DIR / "laporan"

NAMA_CHENG = "MRI otak Cheng (uji tambahan)"
DAFTAR_DATASET = ["PneumoniaMNIST", "BreastMNIST", NAMA_CHENG]


def koma(x, d=2):
    """Angka dengan koma desimal, sesuai penulisan di laporan."""
    return f"{x:.{d}f}".replace(".", ",")


def titik(n):
    """Pemisah ribuan titik, sesuai penulisan di laporan."""
    return f"{n:,}".replace(",", ".")


def angka(teks):
    return float(str(teks).replace(",", "."))


def tampilkan_gambar(wadah, gambar, caption=None):
    """Menampilkan gambar dengan parameter yang kompatibel untuk berbagai versi Streamlit."""
    try:
        wadah.image(gambar, caption=caption, width="stretch")
    except Exception:
        try:
            wadah.image(gambar, caption=caption, use_container_width=True)
        except TypeError:
            wadah.image(gambar, caption=caption, use_column_width=True)


def tampilkan_tabel(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Pemuatan data (dimuat hanya saat dibutuhkan, agar hemat memori)
# ---------------------------------------------------------------------------
@st.cache_resource
def muat_galeri_cheng():
    arsip = np.load(DATA_DIR / "cache_citra224.npz")
    imgs, y, pid, files = arsip["imgs"], arsip["y"], arsip["pid"], arsip["files"]
    fitur = {m: np.load(DATA_DIR / f"fitur_{m}_asli.npy") for m in MODEL_NAMA}
    return imgs, y, pid, files, fitur


@st.cache_resource
def muat_model(nama_model: str):
    return buat_model(nama_model, pretrained=True)


@st.cache_resource
def muat_citra_med(flag: str, ukuran: int):
    z = np.load(MED_DIR / f"{flag}_{ukuran}_gambar.npz")
    return z["img_g"], z["img_q"], z["y_g"].astype(int), z["y_q"].astype(int)


@st.cache_resource
def muat_fitur_med(flag: str, ukuran: int, model: str, varian: str):
    z = np.load(MED_DIR / f"{flag}_{ukuran}_fitur_{model}.npz")
    return z[f"fg__{model}__{varian}"], z[f"fq__{model}__{varian}"]


@st.cache_data
def hitung_metrik(flag: str, ukuran: int, model: str, varian: str, jarak: str):
    fg, fq = muat_fitur_med(flag, ukuran, model, varian)
    _, _, y_g, y_q = muat_citra_med(flag, ukuran)
    return metrik_semua(fg, fq, y_g, y_q, jarak)


@st.cache_data
def baca_laporan(nama: str) -> pd.DataFrame:
    return pd.read_csv(LAP_DIR / f"{nama}.csv", dtype=str)


def acuan_laporan(nama, ukuran, model, varian, jarak):
    """Angka mAP@5 pada laporan untuk konfigurasi yang sama, atau None bila tidak ada."""
    d = MEDMNIST[nama]["singkat"]
    if jarak == "cosine":
        t = baca_laporan("tabel6_clahe")
        baris = t[(t["Dataset"] == d) & (t["Ukuran (piksel)"] == str(ukuran)) & (t["Model"] == model)]
        kolom = "Asli" if varian == "asli" else "CLAHE"
    elif varian == "asli":
        t = baca_laporan("tabel3_reproduksi")
        baris = t[(t["Dataset"] == d) & (t["Ukuran (piksel)"] == str(ukuran)) & (t["Model"] == model)]
        kolom = "mAP@5 Euclidean"
    else:
        return None
    if len(baris) != 1:
        return None
    return angka(baris.iloc[0][kolom])


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Pengaturan Temu Kembali")

dataset = st.sidebar.radio(
    "Dataset:",
    options=DAFTAR_DATASET,
    index=0,
    help="BreastMNIST dan PneumoniaMNIST adalah dataset utama. MRI otak Cheng adalah uji tambahan."
)
adalah_cheng = dataset == NAMA_CHENG

if adalah_cheng:
    model_terpilih = st.sidebar.radio(
        "Pilihan Arsitektur Model:", options=MODEL_NAMA, index=0,
        help="Model CNN pra-latih ImageNet sebagai ekstraktor fitur."
    )
    sumber_kueri = st.sidebar.radio("Sumber Citra Kueri:", options=["Pilih dari dataset", "Unggah citra"], index=0)
else:
    ukuran_med = st.sidebar.radio("Ukuran citra (piksel):", options=[64, 128], index=1, horizontal=True)
    model_terpilih = st.sidebar.radio("Pilihan Arsitektur Model:", options=["ResNet50", "DenseNet121"], index=1)
    varian_nama = st.sidebar.radio(
        "Praproses:", options=["Citra asli", "CLAHE"], index=0,
        help="CLAHE adalah perbaikan kontras. Pada laporan, CLAHE tidak memperbaiki hasil secara nyata."
    )
    varian_kode = "asli" if varian_nama == "Citra asli" else "clahe"
    jarak_nama = st.sidebar.radio(
        "Jarak:", options=["Cosine", "Euclidean mentah"], index=0,
        help="Euclidean setelah normalisasi L2 memberi urutan yang sama dengan cosine (lihat Tabel 5 laporan)."
    )
    jarak_kode = "cosine" if jarak_nama == "Cosine" else "euclid_mentah"

k_hasil = st.sidebar.slider("Jumlah Hasil Serupa (k):", min_value=3, max_value=10, value=5, step=1,
                            help="Banyaknya citra galeri paling mirip yang ditampilkan.")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Aplikasi Demo CBMIR Citra Medis")
st.caption(
    "Temu kembali citra medis berbasis isi (Content-Based Medical Image Retrieval) dengan fitur CNN pra-latih ImageNet "
    "tanpa dilatih ulang, pada BreastMNIST, PneumoniaMNIST, dan MRI otak Cheng."
)

tab_pencarian, tab_hasil, tab_tentang = st.tabs(["Pencarian", "Hasil percobaan", "Tentang"])


def baris_hasil(wadah_utama, imgs, indeks, kelas, nilai, label_nilai, sesuai, pasien=None, per_baris=5):
    """Menampilkan hasil pencarian dalam beberapa baris kolom."""
    k = len(indeks)
    for mulai in range(0, k, per_baris):
        kolom = st.columns(per_baris)
        for j in range(min(per_baris, k - mulai)):
            pos = mulai + j
            with kolom[j]:
                tampilkan_gambar(kolom[j], imgs[indeks[pos]])
                kolom[j].markdown(f"**Peringkat {pos + 1}**")
                kolom[j].markdown(f"Kelas: **{kelas[pos]}**")
                kolom[j].markdown(f"{label_nilai}: `{nilai[pos]:.3f}`")
                if pasien is not None:
                    kolom[j].markdown(f"Pasien: `{pasien[pos]}`")
                if sesuai is not None:
                    kolom[j].markdown(":green[**[SESUAI]**]" if sesuai[pos] else ":red[**[BEDA]**]")


# ---------------------------------------------------------------------------
# TAB 2: HASIL PERCOBAAN (semua angka diambil dari laporan akhir)
# ---------------------------------------------------------------------------
with tab_hasil:
    st.subheader("Hasil percobaan pada laporan akhir")
    st.caption("Seluruh tabel di bawah ini sama dengan tabel pada laporan. Semua angka dalam persen kecuali dinyatakan lain.")
    t1, t2, t3, t4 = st.tabs(["Reproduksi (Skenario 1)", "Pilihan jarak (Skenario 2)", "CLAHE (Skenario 3)", "MRI otak Cheng (Skenario 4)"])

    with t1:
        st.markdown(
            "Alur kerja Mahbod dkk. (2025) dijalankan ulang pada BreastMNIST dan PneumoniaMNIST dengan 3 ukuran citra, 4 model, dan 2 jarak "
            "(48 konfigurasi). Rata-rata selisih mutlak mAP@5 terhadap angka makalah adalah 1,64 poin. "
            "Sebanyak 32 konfigurasi berada dalam 2 poin dan 43 dalam 3 poin dari angka makalah."
        )
        tampilkan_tabel(baca_laporan("tabel3_reproduksi"))
        st.write("Rata-rata selisih mutlak terhadap angka makalah (poin persen):")
        tampilkan_tabel(baca_laporan("tabel4_selisih"))
    with t2:
        st.markdown(
            "Euclidean setelah normalisasi L2 menghasilkan lima hasil teratas yang identik dengan cosine. "
            "Euclidean pada fitur mentah berbeda: hanya sebagian kecil kueri yang lima hasil teratasnya sama dengan cosine."
        )
        tampilkan_tabel(baca_laporan("tabel5_jarak"))
    with t3:
        st.markdown(
            "Dari 8 konfigurasi (jarak cosine), tidak ada yang membaik secara nyata, 5 tidak berbeda nyata, dan 3 memburuk secara nyata. "
            "Perubahan dinilai dengan bootstrap berpasangan (selang kepercayaan 95%)."
        )
        tampilkan_tabel(baca_laporan("tabel6_clahe"))
    with t4:
        st.markdown(
            "Empat kondisi pada MRI otak Cheng dengan lima lipatan (rata-rata ± simpangan baku): S1 citra asli dengan pembagian per pasien, "
            "S2 ditambah augmentasi galeri, S3 CLAHE ditambah augmentasi galeri, dan S4 citra asli dengan pembagian acak per irisan sebagai pembanding kebocoran data. "
            "Pada S4, mAP@5 naik 6,92 sampai 7,72 poin dibanding S1, sedangkan mAP penuh tetap sekitar 50% pada semua kondisi."
        )
        tampilkan_tabel(baca_laporan("tabel7_cheng"))

# ---------------------------------------------------------------------------
# TAB 3: TENTANG
# ---------------------------------------------------------------------------
with tab_tentang:
    st.subheader("Tentang Aplikasi dan Metodologi")
    st.markdown(
        """
        ### Dataset
        | Dataset | Modalitas | Kelas | Jumlah citra | Peran |
        |---|---|---|---|---|
        | BreastMNIST | Ultrasonografi payudara | 2 (ganas, normal atau jinak) | 780 (latih 546, validasi 78, uji 156) | Utama |
        | PneumoniaMNIST | Rontgen dada anak | 2 (normal, pneumonia) | 5.856 (latih 4.708, validasi 524, uji 624) | Utama |
        | MRI otak Cheng | MRI T1 dengan kontras | 3 (meningioma 708, glioma 1.426, hipofisis 930) | 3.064 irisan dari 233 pasien | Uji tambahan |

        BreastMNIST dan PneumoniaMNIST berasal dari koleksi MedMNIST v2 (Yang dkk., 2023) dalam versi MedMNIST+ (Doerrich dkk., 2025), lisensi CC BY 4.0. Dataset Cheng:
        J. Cheng, "Brain tumor dataset," figshare, 2017, [doi:10.6084/m9.figshare.1512427.v5](https://doi.org/10.6084/m9.figshare.1512427.v5) (CC BY 4.0).

        ---
        ### Metode
        1. **Ekstraksi fitur:** CNN pra-latih ImageNet (ResNet50 dan DenseNet121 pada MedMNIST, ditambah MobileNetV2 pada Cheng) tanpa dilatih ulang. Fitur diambil dengan global average pooling.
        2. **Pencarian:** jarak cosine (atau Euclidean) antara fitur kueri dan fitur galeri. Pada MedMNIST, galeri adalah data latih dan kueri adalah data uji.
        3. **Relevansi:** citra galeri dianggap relevan bila kelasnya sama dengan kueri.
        4. **Metrik:** mAP@5, mMV@5, ACC@1, ACC@3, ACC@5 dengan definisi kode penulis makalah acuan (Mahbod dkk., 2025). Pada Cheng ditambah P@10 dan mAP penuh.
        5. **Acuan utama:** A. Mahbod, N. Saeidi, S. Hatamikia, dan R. Woitek, "Evaluating pre-trained convolutional neural networks and foundation models as feature extractors for content-based medical image retrieval," *Eng. Appl. Artif. Intell.*, vol. 150, 2025, Art. no. 110571.

        ---
        ### Keterbatasan
        - Bobot dilatih pada citra alami ImageNet dan tidak diadaptasi ke domain medis.
        - Reproduksi utama memakai PyTorch dengan bobot torchvision. Kode Keras asli penulis makalah acuan juga dijalankan terpisah di Google Colab, dan hasilnya sama dengan angka makalah (selisih mutlak rata-rata 0,00 poin pada 24 konfigurasi dengan jarak Euclidean).
        - Relevansi dinilai pada tingkat kelas, bukan kemiripan visual lesi.
        - Citra MedMNIST berukuran kecil (64 dan 128 piksel).
        - Pada Cheng, protokol aplikasi (semua pasien lain sebagai galeri) berbeda dari protokol laporan (lima lipatan per pasien).
        - Belum divalidasi secara klinis.

        ---
        ### Pernyataan Batasan Medis
        **Aplikasi ini adalah purwarupa akademik untuk tugas perkuliahan dan BUKAN alat diagnosis medis.**

        ---
        ### Pengembang
        - **Muhammad Iqbal Fadel** (202310370311268)
        - **Achmad Rizqy Nur** (202310370311430)
        - Final Project Temu Kembali Citra, Program Studi Informatika, Universitas Muhammadiyah Malang
        """
    )


# ---------------------------------------------------------------------------
# TAB 1: PENCARIAN (ditulis paling akhir agar st.stop() tidak menyembunyikan tab lain)
# ---------------------------------------------------------------------------
with tab_pencarian:
    if not adalah_cheng:
        # ------------------------- BreastMNIST dan PneumoniaMNIST -------------------------
        info = MEDMNIST[dataset]
        flag, nama_kelas = info["flag"], info["kelas"]
        berkas_gambar = MED_DIR / f"{flag}_{ukuran_med}_gambar.npz"
        berkas_fitur = MED_DIR / f"{flag}_{ukuran_med}_fitur_{model_terpilih}.npz"
        if not (berkas_gambar.exists() and berkas_fitur.exists()):
            st.warning(
                f"Berkas data belum ada: data_ringan/medmnist/{berkas_gambar.name} atau {berkas_fitur.name}. "
                "Pastikan folder data_ringan lengkap, atau buat ulang dengan buat_data_ringan.py dari folder data."
            )
            st.stop()

        img_g, img_q, y_g, y_q = muat_citra_med(flag, ukuran_med)
        fg, fq = muat_fitur_med(flag, ukuran_med, model_terpilih, varian_kode)

        st.subheader(f"{dataset}: kueri dari data uji, galeri dari data latih")
        st.caption(
            f"Galeri: {titik(len(y_g))} citra latih. Kueri: {titik(len(y_q))} citra uji. "
            "Relevan berarti kelasnya sama dengan kueri. Pembagian data mengikuti pembagian baku MedMNIST, "
            "sama seperti pada laporan."
        )

        kol1, kol2 = st.columns([1, 2])
        with kol1:
            pilihan_kelas = st.selectbox("Saring kueri berdasarkan kelas:", ["Semua"] + [nama_kelas[i] for i in sorted(nama_kelas)])
        if pilihan_kelas == "Semua":
            daftar = list(range(len(y_q)))
        else:
            kode = [i for i, n in nama_kelas.items() if n == pilihan_kelas][0]
            daftar = np.where(y_q == kode)[0].tolist()
        with kol2:
            if len(daftar) > 1:
                urutan = st.slider(f"Nomor kueri ({pilihan_kelas}):", 1, len(daftar), 1, key=f"urut_{flag}_{pilihan_kelas}")
            else:
                urutan = 1
        iq = daftar[urutan - 1]

        idx, dist = peringkat(fg, fq[iq:iq + 1], jarak_kode, k_hasil)
        idx, dist = idx[0], dist[0]
        nilai = 1.0 - dist if jarak_kode == "cosine" else dist
        label_nilai = "Kemiripan kosinus" if jarak_kode == "cosine" else "Jarak Euclidean"
        kelas_hasil = [nama_kelas[int(y_g[j])] for j in idx]
        sesuai = [int(y_g[j]) == int(y_q[iq]) for j in idx]

        st.markdown("---")
        st.write("### Citra Kueri Terpilih")
        c_img, c_info = st.columns([1, 3])
        with c_img:
            tampilkan_gambar(st, img_q[iq], caption=f"Indeks kueri: {iq}")
        with c_info:
            st.markdown(f"- **Kelas asli:** `{nama_kelas[int(y_q[iq])]}`")
            st.markdown(f"- **Model fitur:** `{model_terpilih}` ({ukuran_med} piksel, {varian_nama.lower()})")
            st.markdown(f"- **Jarak:** `{jarak_nama}`")

        st.markdown("---")
        st.write(f"### {k_hasil} Hasil Pencarian Paling Mirip")
        baris_hasil(st, img_g, idx, kelas_hasil, nilai, label_nilai, sesuai)
        ap = ap_at_k(int(y_q[iq]), [int(y_g[j]) for j in idx], k_hasil)
        st.markdown(f"#### Hasil sesuai: {sum(sesuai)} dari {k_hasil}. AP@{k_hasil} untuk kueri ini: {koma(ap * 100)}%")
        if varian_kode == "clahe":
            st.caption("Pada varian CLAHE, kueri dan galeri diberi CLAHE sebelum fitur diekstrak. Gambar yang ditampilkan tetap citra asli.")

        with st.expander("Hasil pada seluruh kueri uji (konfigurasi ini) dan perbandingan dengan laporan", expanded=False):
            m = hitung_metrik(flag, ukuran_med, model_terpilih, varian_kode, jarak_kode)
            kolom_m = st.columns(5)
            for kc, nama_m in zip(kolom_m, ["mAP@5", "mMV@5", "ACC@1", "ACC@3", "ACC@5"]):
                kc.metric(nama_m, f"{koma(m[nama_m])}%")
            acuan = acuan_laporan(dataset, ukuran_med, model_terpilih, varian_kode, jarak_kode)
            if acuan is None:
                st.caption("Konfigurasi ini tidak ada pada tabel laporan, sehingga tidak ada angka pembanding.")
            else:
                # Dibulatkan dulu, dan "+ 0.0" mengubah -0.0 menjadi 0.0 agar tidak tampil "-0,00".
                selisih = round(m['mAP@5'] - acuan, 2) + 0.0
                st.markdown(
                    f"mAP@5 pada laporan untuk konfigurasi ini: **{koma(acuan)}%**. "
                    f"Selisih aplikasi dikurangi laporan: **{koma(selisih)} poin**."
                )
            st.caption("Metrik dihitung dari fitur yang sama dengan percobaan pada laporan. Definisi mengikuti kode penulis makalah acuan (Mahbod dkk., 2025).")

    else:
        # ------------------------- MRI otak Cheng -------------------------
        imgs, y, pid, files, fitur_semua = muat_galeri_cheng()
        G_model = fitur_semua[model_terpilih]
        st.info(
            "Catatan protokol: di aplikasi ini galeri adalah semua irisan dari pasien lain (3.064 irisan dikurangi irisan pasien kueri). "
            "Pada laporan dipakai lima lipatan per pasien, sehingga hasil per kueri di sini adalah peragaan prinsip, bukan angka laporan."
        )

        if sumber_kueri == "Pilih dari dataset":
            st.subheader("Mode Kueri: Memilih dari Koleksi Dataset")
            c1, c2 = st.columns([1, 2])
            with c1:
                pilihan_kelas = st.selectbox("Saring Berdasarkan Kelas Tumor:", ["Semua", "Meningioma", "Glioma", "Hipofisis"], index=0)
            if pilihan_kelas == "Semua":
                daftar_indeks = list(range(len(imgs)))
            else:
                kode = {"Meningioma": 0, "Glioma": 1, "Hipofisis": 2}[pilihan_kelas]
                daftar_indeks = np.where(y == kode)[0].tolist()
            with c2:
                urutan = st.slider(f"Nomor Irisan pada Kategori ({pilihan_kelas}):", 1, len(daftar_indeks), 1,
                                   key=f"urut_cheng_{pilihan_kelas}")
            indeks_kueri = daftar_indeks[urutan - 1]

            sembunyikan_pasien = st.checkbox(
                "Sembunyikan semua irisan dari pasien yang sama (disarankan)", value=True,
                help="Menghindari hasil bias akibat kemiripan irisan dari pasien yang sama."
            )
            st.caption(
                "Tanpa penyaringan ini, kueri akan menemukan irisan lain dari pasien yang sama sehingga hasil pencarian "
                "terlihat terlalu bagus secara semu. Ini sama dengan temuan pada laporan: pembagian acak per irisan menaikkan "
                "mAP@5 sebesar 6,92 sampai 7,72 poin dibanding pembagian per pasien."
            )

            st.markdown("---")
            st.write("### Citra Kueri Terpilih")
            c_img, c_info = st.columns([1, 3])
            with c_img:
                tampilkan_gambar(st, imgs[indeks_kueri], caption=f"Indeks Galeri: {indeks_kueri}")
            with c_info:
                st.markdown(f"- **Kelas Asli:** `{NAMA_KELAS[y[indeks_kueri]].capitalize()}`")
                st.markdown(f"- **ID Pasien:** `{pid[indeks_kueri]}`")
                st.markdown(f"- **Nama Berkas:** `{files[indeks_kueri]}`")
                st.markdown(f"- **Model Fitur:** `{model_terpilih}`")

            urut_hasil, sim_hasil = cari(
                q=G_model[indeks_kueri], G=G_model, pid=pid, k=k_hasil, kecualikan_indeks=indeks_kueri,
                kecualikan_pasien=pid[indeks_kueri] if sembunyikan_pasien else None
            )
            st.markdown("---")
            st.write(f"### {k_hasil} Hasil Pencarian Paling Mirip")
            sesuai = [y[j] == y[indeks_kueri] for j in urut_hasil]
            baris_hasil(st, imgs, urut_hasil, [NAMA_KELAS[y[j]] for j in urut_hasil], sim_hasil, "Kemiripan",
                        sesuai, pasien=[pid[j] for j in urut_hasil])
            st.markdown(f"#### Hasil sesuai: {sum(sesuai)} dari {k_hasil}")

        else:
            st.subheader("Mode Kueri: Mengunggah Citra Eksternal")
            berkas_unggah = st.file_uploader("Unggah berkas citra MRI (format PNG, JPG, JPEG, maksimal 10 MB):", type=["png", "jpg", "jpeg"])
            if berkas_unggah is not None:
                if berkas_unggah.size > 10 * 1024 * 1024:
                    st.error("Ukuran berkas melebihi batas 10 MB yang diizinkan.")
                else:
                    citra_224 = praproses_unggahan(Image.open(berkas_unggah))
                    try:
                        with st.spinner(f"Memuat model {model_terpilih} dan mengekstrak vektor fitur citra..."):
                            model = muat_model(model_terpilih)
                            q_vektor = ekstrak(model, np.expand_dims(citra_224, axis=0))[0]
                    except Exception as e:
                        st.error(
                            f"Model {model_terpilih} tidak dapat dimuat ({type(e).__name__}). Bobotnya belum tersimpan di komputer ini "
                            "dan butuh internet untuk diunduh. Jalankan siapkan_bobot.py sekali saat ada internet, atau pakai MobileNetV2."
                        )
                        st.stop()
                    urut_hasil, sim_hasil = cari(q=q_vektor, G=G_model, pid=pid, k=k_hasil)
                    if len(sim_hasil) > 0 and sim_hasil[0] >= 0.999:
                        st.warning("Nilai kemiripan peringkat 1 mencapai 0,999 atau lebih. Citra yang Anda unggah kemungkinan identik dengan salah satu irisan di galeri.")
                    kelas_mayoritas, jumlah_mayoritas = Counter([y[j] for j in urut_hasil]).most_common(1)[0]
                    st.info(
                        f"**Kelas terbanyak pada {k_hasil} hasil teratas: {NAMA_KELAS[kelas_mayoritas].capitalize()} "
                        f"({jumlah_mayoritas} dari {k_hasil})**.\n\n"
                        "*Keterangan: ini hanya gambaran kelas tetangga terdekat di galeri dan bukan diagnosis medis.*"
                    )
                    st.markdown("---")
                    st.write("### Citra Kueri Unggahan")
                    c_img, c_info = st.columns([1, 3])
                    with c_img:
                        tampilkan_gambar(st, citra_224, caption="Kueri setelah praproses (224x224)")
                    with c_info:
                        st.markdown(f"- **Nama Berkas:** `{berkas_unggah.name}`")
                        st.markdown(f"- **Ukuran Berkas:** `{berkas_unggah.size / 1024:.2f} KB`")
                        st.markdown(f"- **Model Ekstraktor:** `{model_terpilih}`")
                    st.markdown("---")
                    st.write(f"### {k_hasil} Hasil Pencarian Paling Mirip dari Galeri")
                    baris_hasil(st, imgs, urut_hasil, [NAMA_KELAS[y[j]] for j in urut_hasil], sim_hasil, "Kemiripan",
                                None, pasien=[pid[j] for j in urut_hasil])
