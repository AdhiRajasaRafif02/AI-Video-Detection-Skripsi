"""Buat manifes tetap untuk probe DecepTIV (aturan di docs/10, ditetapkan sebelum fitur ada).

Aturan:
  * Pasangan = (kategori, nomor). Nomor yang sama = isi yang sama di Real dan semua generator.
  * Pengecualian tingkat pasangan: buang pasangan bila video MANA PUN di dalamnya (Real, Hunyuan,
    Open-Sora, dan Veo3 untuk pasangan test) punya durasi < 2,0 s, FPS < 11,5, atau gagal dibaca.
    (Aturan yang sama dengan v2 ComGenVid: jendela ReStraV 24 frame / 2 s butuh >= 2 s dan FPS cukup.)
  * Split memakai berkas splits resmi DecepTIV (train/val/test), tanpa diubah.
  * Subsampling hanya untuk menekan biaya ekstraksi: train N_TRAIN pasangan acak (seed tetap),
    val dan test semua pasangan.
  * Tiap pasangan train/val = Real + SATU generator palsu (dipilih acak, seed tetap),
    tiap pasangan test = Real + Hunyuan + Open-Sora + Veo3.
Label: 1 = real, 0 = palsu.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261218
N_TRAIN = 800
FAKE_LATIH = ["HunyuanVideo", "Open-Sora"]
DUR_MIN, FPS_MIN = 2.0, 11.5
KATEGORI = ["Firefighter", "Soldier", "Weather"]


def baca_split(akar, kat, s):
    p = Path(akar) / "Real" / kat / "splits" / f"{s}.txt"
    return [l.strip() for l in p.read_text().splitlines() if l.strip()]


def main(akar, meta_csv, keluar):
    meta = pd.read_csv(meta_csv, dtype={"id": str})
    meta["buruk"] = meta["galat"].notna() if "galat" in meta else False
    meta["buruk"] = meta["buruk"] | (meta["durasi"] < DUR_MIN) | (meta["fps"] < FPS_MIN)
    rng = np.random.RandomState(SEED)
    pasangan = []
    for kat in KATEGORI:
        for s in ["train", "val", "test"]:
            for i in baca_split(akar, kat, s):
                pasangan.append((kat, i, s))
    pas = pd.DataFrame(pasangan, columns=["kategori", "id", "split"])
    # pengecualian tingkat pasangan
    wajib = {"train": ["Real"] + FAKE_LATIH, "val": ["Real"] + FAKE_LATIH,
             "test": ["Real"] + FAKE_LATIH + ["Veo3-T2V"]}
    buruk_set = set()
    for r in pas.itertuples():
        for g in wajib[r.split]:
            m = meta[(meta.generator == g) & (meta.kategori == r.kategori) & (meta.id == r.id)]
            if m.empty or m.iloc[0]["buruk"]:
                buruk_set.add((r.kategori, r.id))
    pas["dibuang"] = [(k, i) in buruk_set for k, i in zip(pas.kategori, pas.id)]
    print("Pasangan per split (sebelum/sesudah buang):")
    for s in ["train", "val", "test"]:
        sub = pas[pas.split == s]
        print(f"  {s}: {len(sub)} -> {(~sub.dibuang).sum()} (dibuang {sub.dibuang.sum()})")
    pas = pas[~pas.dibuang].copy()
    # subsampling train
    tr = pas[pas.split == "train"]
    tr = tr.iloc[np.sort(rng.choice(len(tr), size=min(N_TRAIN, len(tr)), replace=False))]
    pas = pd.concat([tr, pas[pas.split != "train"]])
    baris = []
    for r in pas.itertuples():
        pid = f"{r.kategori}/{r.id}"
        p = lambda g: f"{g}/{r.kategori}/videos/{r.id}.mp4"
        baris.append((pid, "Real", 1, r.split, p("Real")))
        if r.split == "test":
            for g in FAKE_LATIH + ["Veo3-T2V"]:
                baris.append((pid, g, 0, r.split, p(g)))
        else:
            g = FAKE_LATIH[rng.randint(2)]
            baris.append((pid, g, 0, r.split, p(g)))
    man = pd.DataFrame(baris, columns=["pair_id", "generator", "label", "split", "path"])
    man.to_csv(keluar, index=False)
    print(man.groupby(["split", "generator"]).size().unstack(fill_value=0))
    print(f"Total {len(man)} video -> {keluar}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
