"""Mengunduh bobot ImageNet ketiga model ke folder cache_torch (cukup sekali, butuh internet).
Setelah ini, mode unggah citra pada dataset Cheng bisa dipakai tanpa internet untuk semua model."""
import os
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / "cache_torch"))

from inti import MODEL_NAMA, buat_model

print("Folder bobot:", os.environ["TORCH_HOME"])
for nama in MODEL_NAMA:
    print("Memuat", nama, "...", flush=True)
    buat_model(nama, pretrained=True)
print("Selesai. Bobot ketiga model sudah tersimpan.")
