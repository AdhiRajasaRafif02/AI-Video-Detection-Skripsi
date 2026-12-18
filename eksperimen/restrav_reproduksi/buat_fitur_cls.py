"""Hitung 21 fitur ReStraV dari array CLS saja (384-D per frame) yang sudah tersimpan di HDF5.
Ini varian "B0-CLS": geometri yang sama persis, tetapi ruang embedding hanya token CLS.
Beda dengan ReStraV asli (CLS + patch = 98.688-D). CLS disimpan float16, lalu dihitung float32.
Pakai: python buat_fitur_cls.py --in X.h5 --out X_cls.h5
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from restrav_lokal import features_from_Z  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
with h5py.File(a.inp, "r") as f:
    cls = f["cls"][:].astype(np.float32)
    meta = {k: f[k][:] for k in f.keys() if k not in ("cls", "features")}
    f_old = f["features"][:]
feats = []
with torch.no_grad():
    for i in range(0, len(cls), 256):
        feats.append(features_from_Z(torch.from_numpy(cls[i:i + 256])).numpy())
feats = np.concatenate(feats).astype(np.float32)
print("fitur CLS:", feats.shape, "NaN:", int(np.isnan(feats).sum()),
      "korelasi rata-rata dgn fitur CLS+patch (per kolom):", np.round(np.mean([np.corrcoef(feats[:, j], f_old[:, j])[0, 1] for j in range(21)]), 3))
with h5py.File(a.out, "w") as g:
    g.create_dataset("features", data=feats)
    for k, v in meta.items():
        g.create_dataset(k, data=v, dtype=h5py.string_dtype() if v.dtype == object else v.dtype)
