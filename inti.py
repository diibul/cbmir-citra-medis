from collections import Counter

import numpy as np, cv2, torch, torchvision
import torch.nn.functional as F
from PIL import Image

UKURAN = 224
NAMA_KELAS = {0: "meningioma", 1: "glioma", 2: "hipofisis"}
MODEL_NAMA = ["MobileNetV2", "ResNet50", "DenseNet121"]
_RATA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_SIMP = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def praproses_unggahan(gambar: Image.Image) -> np.ndarray:
    """Citra unggahan -> uint8 224x224 abu-abu, langkah sama seperti data galeri."""
    g = np.array(gambar.convert("L"), dtype=np.float32)
    rentang = g.max() - g.min()
    g = (255 * (g - g.min()) / (rentang if rentang > 0 else 1)).astype(np.uint8)
    return cv2.resize(g, (UKURAN, UKURAN), interpolation=cv2.INTER_AREA)


def buat_model(nama: str, pretrained: bool = True):
    tv = torchvision.models
    if nama == "MobileNetV2":
        m = tv.mobilenet_v2(weights=tv.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None); m.classifier = torch.nn.Identity()
    elif nama == "ResNet50":
        m = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None); m.fc = torch.nn.Identity()
    elif nama == "DenseNet121":
        m = tv.densenet121(weights=tv.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None); m.classifier = torch.nn.Identity()
    else:
        raise ValueError(nama)
    return m.eval()


@torch.no_grad()
def ekstrak(model, imgs: np.ndarray, bs: int = 32) -> np.ndarray:
    """imgs (n,224,224) uint8 -> fitur GAP ternormalisasi L2, float32 (n,d)."""
    keluar = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs])).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
        x = (x - _RATA) / _SIMP
        keluar.append(model(x).float().numpy())
    f = np.concatenate(keluar)
    return (f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def cari(q: np.ndarray, G: np.ndarray, pid: np.ndarray, k: int = 5,
         kecualikan_indeks=None, kecualikan_pasien=None):
    """q (d,), G (N,d), keduanya L2-normal. Kembalikan (indeks, kemiripan) k teratas."""
    sim = G @ q
    if kecualikan_indeks is not None:
        sim[kecualikan_indeks] = -np.inf
    if kecualikan_pasien is not None:
        sim[pid == kecualikan_pasien] = -np.inf
    urut = np.argsort(-sim)[:k]
    return urut, sim[urut]


# ---------------------------------------------------------------------------
# MedMNIST (BreastMNIST dan PneumoniaMNIST): kueri dari data uji, galeri dari data latih.
# Metrik dan pencarian disalin dari notebook percobaan (definisi mengikuti kode penulis makalah acuan),
# agar angka di aplikasi sama dengan laporan.
# ---------------------------------------------------------------------------
MEDMNIST = {
    "BreastMNIST": {"flag": "breastmnist", "singkat": "Breast", "kelas": {0: "ganas", 1: "normal atau jinak"}},
    "PneumoniaMNIST": {"flag": "pneumoniamnist", "singkat": "Pneumonia", "kelas": {0: "normal", 1: "pneumonia"}},
}


def ap_at_k(q, ret, k):
    ret = list(ret)[:k]
    hits, s = 0, 0.0
    for i, p in enumerate(ret):
        if p == q:
            hits += 1
            s += hits / (i + 1.0)
    return 0.0 if hits == 0 else s / hits


def hit_at(q, ret, n):
    return 1.0 if any(p == q for p in list(ret)[:n]) else 0.0


def mmv_at_k(q, ret, k):
    c = Counter(list(ret)[:k])
    top = max(c.values())
    return 1.0 if any(lab == q for lab, v in c.items() if v == top) else 0.0


def peringkat(G, Q, jarak: str = "cosine", k: int = 5):
    """G (N,d) galeri, Q (m,d) kueri, fitur mentah (belum dinormalisasi).
    jarak: 'cosine' atau 'euclid_mentah'. Kembalikan (indeks, jarak) k teratas, urutan stabil."""
    g, q = torch.as_tensor(G), torch.as_tensor(Q)
    if jarak == "cosine":
        d = 1.0 - F.normalize(q, dim=1) @ F.normalize(g, dim=1).T
    elif jarak == "euclid_mentah":
        d = torch.cdist(q, g, compute_mode="donot_use_mm_for_euclid_dist")
    else:
        raise ValueError(jarak)
    s = torch.sort(d, dim=1, stable=True)
    return s.indices[:, :k].numpy(), s.values[:, :k].numpy()


def metrik_semua(G, Q, y_g, y_q, jarak: str = "cosine", k: int = 5) -> dict:
    """mAP@5, mMV@5, ACC@1, ACC@3, ACC@5 (persen) atas seluruh kueri."""
    idx, _ = peringkat(G, Q, jarak, k)
    baris = []
    for i in range(len(y_q)):
        q = int(y_q[i])
        ret = [int(y_g[j]) for j in idx[i][:k]]
        baris.append([ap_at_k(q, ret, k), mmv_at_k(q, ret, k), hit_at(q, ret, 1), hit_at(q, ret, 3), hit_at(q, ret, 5)])
    nilai = np.mean(baris, axis=0) * 100
    return dict(zip(["mAP@5", "mMV@5", "ACC@1", "ACC@3", "ACC@5"], nilai.tolist()))
