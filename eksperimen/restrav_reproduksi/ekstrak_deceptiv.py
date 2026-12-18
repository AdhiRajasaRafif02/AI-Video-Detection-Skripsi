"""Ekstraksi fitur ReStraV untuk subset DecepTIV, dikendalikan oleh manifes (docs/10).

Beda dengan ekstrak_fitur.py (ComGenVid):
  1. Pra-pemrosesan frame: center-crop persegi (sisi terpendek) lalu resize 224x224 bicubik.
     Kode upstream meremas (squash) frame ke 224x224, sehingga rasio gambar yang berbeda antar
     kelas (mis. Hunyuan 624x832 potret, video asli lanskap) menjadi distorsi berbeda
     = jalan pintas rasio gambar. Crop persegi memperlakukan semua kelas sama.
  2. Dalam satu lintasan DINOv2 yang sama, dihitung dua set 21 fitur: urutan asli dan urutan
     frame diacak (permutasi dengan seed dari nama berkas). Permutasi disimpan. Ini kontrol
     "acak urutan frame" tanpa ekstraksi ulang.
Label: 1 = real, 0 = fake (sama dengan upstream). Bisa dilanjutkan.
"""
import argparse
import time
import zlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

import restrav_lokal as rl

T = 24
D_CLS = 384
SEED_ACAK = 20261218


def preprocess_persegi(frames):
    """frames uint8 [T,3,H,W] -> float [T,3,224,224], center-crop persegi lalu resize."""
    frames = frames.float() / 255.0
    h, w = frames.shape[-2:]
    s = min(h, w)
    frames = TF.center_crop(frames, [s, s])
    return torch.stack([TF.resize(x, [224, 224], InterpolationMode.BICUBIC, antialias=True) for x in frames])


@torch.no_grad()
def embed_persegi(video_path, device):
    model = rl.load_dinov2(device)
    clip = rl.decode_clip(video_path, T=T, window_sec=2.0)
    feats = model.forward_features(preprocess_persegi(clip).to(device))
    cls = feats["x_norm_clstoken"]
    tokens = torch.cat([cls.unsqueeze(1), feats["x_norm_patchtokens"]], dim=1)
    return tokens.flatten(1).unsqueeze(0), cls


def permutasi(path):
    return np.random.RandomState(zlib.crc32(path.encode()) ^ SEED_ACAK).permutation(T)


def buka_h5(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = h5py.File(path, "a")
    if "path" not in f:
        s = h5py.string_dtype()
        for k in ("path", "generator", "split", "pair_id"):
            f.create_dataset(k, (0,), maxshape=(None,), dtype=s)
        f.create_dataset("label", (0,), maxshape=(None,), dtype="i")
        f.create_dataset("features", (0, 21), maxshape=(None, 21), dtype="f")
        f.create_dataset("features_acak", (0, 21), maxshape=(None, 21), dtype="f")
        f.create_dataset("perm", (0, T), maxshape=(None, T), dtype="i1")
        f.create_dataset("cls", (0, T, D_CLS), maxshape=(None, T, D_CLS), dtype="f2", chunks=(64, T, D_CLS))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=r"D:\Skripsi\data\deceptiv\video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maks", type=int, default=0, help="batasi N video (uji coba)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    man = pd.read_csv(a.manifest)
    if a.maks:
        man = man.sample(a.maks, random_state=1)
    out = Path(a.out)
    f = buka_h5(out)
    sudah = {p.decode() if isinstance(p, bytes) else p for p in f["path"][:]}
    todo = man[~man["path"].isin(sudah)]
    gagal_log = out.with_suffix(".gagal.txt")
    print(f"{len(man)} dipilih, {len(sudah)} sudah ada, {len(todo)} diproses. Device {a.device}")
    rl.load_dinov2(a.device)
    t0, ok, gagal = time.time(), 0, 0
    for r in tqdm(todo.itertuples(), total=len(todo), desc="Ekstraksi"):
        try:
            Z, cls = embed_persegi(Path(a.root) / r.path, a.device)
            feat = rl.features_from_Z(Z).cpu().numpy()[0]
            perm = permutasi(r.path)
            feat_acak = rl.features_from_Z(Z[:, torch.from_numpy(perm).to(Z.device), :]).cpu().numpy()[0]
        except Exception as e:
            gagal += 1
            with open(gagal_log, "a", encoding="utf-8") as g:
                g.write(f"{r.path}\t{e!r}\n")
            continue
        n = f["path"].shape[0]
        for k in ("path", "generator", "split", "pair_id", "label", "features", "features_acak", "perm", "cls"):
            f[k].resize(n + 1, axis=0)
        f["path"][n], f["generator"][n], f["split"][n], f["pair_id"][n] = r.path, r.generator, r.split, r.pair_id
        f["label"][n] = int(r.label)
        f["features"][n], f["features_acak"][n], f["perm"][n] = feat, feat_acak, perm
        f["cls"][n] = cls.cpu().numpy().astype(np.float16)
        ok += 1
        if ok % 50 == 0:
            f.flush()
    f.close()
    dt = time.time() - t0
    print(f"Selesai: {ok} berhasil, {gagal} gagal, {dt:.0f} s ({dt / max(ok, 1):.2f} s/video)")


if __name__ == "__main__":
    main()
