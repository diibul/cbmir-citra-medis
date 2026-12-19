# Lisensi dan sumber data

Kode program di repositori ini memakai lisensi MIT (lihat berkas `LICENSE`). Lisensi itu tidak mencakup data di folder `data_ringan/`. Data tersebut berasal dari pihak lain dan tetap mengikuti lisensi aslinya, yaitu Creative Commons Attribution 4.0 International (CC BY 4.0).

## Sumber data

| Data | Sumber | Lisensi sumber |
|---|---|---|
| BreastMNIST | Koleksi MedMNIST v2 [1] dalam versi MedMNIST+ [2]. Citra aslinya berasal dari dataset ultrasonografi payudara Al-Dhabyani dkk. [3] | CC BY 4.0 |
| PneumoniaMNIST | Koleksi MedMNIST v2 [1] dalam versi MedMNIST+ [2]. Citra aslinya berasal dari rontgen dada anak Kermany dkk. [4] | CC BY 4.0 |
| MRI otak Cheng | Jun Cheng, "Brain tumor dataset", figshare, versi 5 [5]. Artikel terkait: Cheng dkk. [6] | CC BY 4.0 |

Dasar lisensi MedMNIST: README resmi proyek MedMNIST (https://github.com/MedMNIST/MedMNIST) menyatakan bahwa dataset MedMNIST berlisensi CC BY 4.0, kecuali DermaMNIST yang berlisensi CC BY-NC 4.0. DermaMNIST tidak dipakai di repositori ini.

## Perubahan yang kami lakukan

CC BY 4.0 meminta perubahan terhadap data asli disebutkan. Di repositori ini:

- **MedMNIST (BreastMNIST dan PneumoniaMNIST):** citra pada ukuran 64 dan 128 piksel diambil dari koleksi MedMNIST+, lalu disimpan ulang dalam format `.npz` terkompresi, dipisah menjadi berkas citra dan berkas fitur per model. Berkas fitur berisi hasil ekstraksi dengan CNN pra-latih ImageNet (ResNet50 dan DenseNet121, tanpa dilatih ulang), untuk citra asli dan citra yang diberi CLAHE.
- **MRI otak Cheng:** irisan MRI diubah ukurannya menjadi 224 x 224 piksel dan disimpan dalam berkas `.npz`, dengan label kelas dan nomor pasien dari dataset sumber disimpan di berkas `.npz` yang menyertainya. Fitur dari MobileNetV2, ResNet50, dan DenseNet121 disimpan dalam berkas `.npy`.
- **Tabel hasil** di `data_ringan/laporan/` adalah hasil percobaan kami sendiri, bukan data sumber.

Bobot ImageNet tidak disimpan di repositori ini.

## Catatan penggunaan

- Data dan aplikasi ini dibuat untuk tugas kuliah dan bukan untuk keperluan klinis. Relevansi hasil pencarian ditentukan dari kesamaan kelas, bukan dari penilaian dokter.
- Kode di repositori ini adalah implementasi ulang dengan PyTorch. Alur kerja dan definisi metrik mengikuti Mahbod dkk. [7].
- Pustaka pihak ketiga yang dipakai (misalnya PyTorch, torchvision, dan Streamlit) tetap mengikuti lisensinya masing-masing.
- Bila Anda memakai data di folder ini, sebutkan juga sumber aslinya di atas.

## Daftar pustaka

[1] J. Yang et al., “MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification,” Sci. Data, vol. 10, no. 1, Art. no. 41, 2023, doi: 10.1038/s41597-022-01721-8.

[2] S. Doerrich, F. Di Salvo, J. Brockmann, and C. Ledig, “Rethinking model prototyping through the MedMNIST+ dataset collection,” Sci. Rep., vol. 15, no. 1, Art. no. 7669, 2025, doi: 10.1038/s41598-025-92156-9.

[3] W. Al-Dhabyani, M. Gomaa, H. Khaled, and A. Fahmy, “Dataset of breast ultrasound images,” Data Brief, vol. 28, Art. no. 104863, 2020, doi: 10.1016/j.dib.2019.104863.

[4] D. S. Kermany et al., “Identifying medical diagnoses and treatable diseases by image-based deep learning,” Cell, vol. 172, no. 5, pp. 1122-1131.e9, 2018, doi: 10.1016/j.cell.2018.02.010.

[5] J. Cheng, “Brain tumor dataset,” figshare, ver. 5, 2017, doi: 10.6084/m9.figshare.1512427.v5.

[6] J. Cheng et al., “Enhanced performance of brain tumor classification via tumor region augmentation and partition,” PLoS ONE, vol. 10, no. 10, Art. no. e0140381, 2015, doi: 10.1371/journal.pone.0140381.

[7] A. Mahbod, N. Saeidi, S. Hatamikia, and R. Woitek, “Evaluating pre-trained convolutional neural networks and foundation models as feature extractors for content-based medical image retrieval,” Eng. Appl. Artif. Intell., vol. 150, Art. no. 110571, 2025, doi: 10.1016/j.engappai.2025.110571.
