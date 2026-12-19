"""Manifes paket B (aturan di docs/18, dikunci sebelum ada angka baru): uji pada blok klip yang belum dipakai.

Kolam = pasangan train RESMI DecepTIV (belum pernah dipakai untuk evaluasi/pemilihan model; 800 di antaranya
pernah dipakai melatih di docs/10-14, boleh di peran mana pun). Aturan:
  * Pasangan = (kategori, nomor). Pengecualian tingkat pasangan sama dengan docs/10 (durasi < 2,0 s, FPS < 11,5,
    atau galat baca pada Real/HunyuanVideo/Open-Sora -> pasangan dibuang).
  * Blok = rentang nomor lebar 30 dalam tiap kategori (nomor // 30). Blok diacak (seed tetap) ke peran
    latih/val/uji = 60/20/20 persen JUMLAH BLOK per kategori.
  * Gap: di tiap batas antara dua blok bertetangga berperan BERBEDA, pasangan dalam 5 nomor dari batas itu
    dibuang di kedua sisi, sehingga jarak nomor antar peran >= 11.
  * Semua versi (Real, fake, semua CRF) dari satu nomor berada di satu peran.
  * Peran latih/val: Real + SATU fake (pasangan yang sudah dipakai di v1 mempertahankan fake-nya; sisanya acak
    seed tetap). Peran uji: Real + HunyuanVideo + Open-Sora (Veo3 tidak ada untuk sumber train).
Label: 1 = real, 0 = palsu.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261219
LEBAR, TEPI = 30, 5
FAKE = ["HunyuanVideo", "Open-Sora"]
DUR_MIN, FPS_MIN = 2.0, 11.5
KATEGORI = ["Firefighter", "Soldier", "Weather"]
PERAN = ["latih"] * 6 + ["val"] * 2 + ["uji"] * 2   # 60/20/20


def main(akar, meta_csv, manifest_v1, keluar, keluar_baru):
    meta = pd.read_csv(meta_csv, dtype={"id": str})
    meta["buruk"] = (meta["galat"].notna() if "galat" in meta else False) | (meta["durasi"] < DUR_MIN) | (meta["fps"] < FPS_MIN)
    buruk = {(r.generator, r.kategori, r.id) for r in meta.itertuples() if r.buruk}
    ada = {(r.generator, r.kategori, r.id) for r in meta.itertuples()}
    v1 = pd.read_csv(manifest_v1)
    v1_fake = {}
    for r in v1[(v1.label == 0) & (v1.split != "test")].itertuples():
        v1_fake[r.pair_id] = r.generator
    rng = np.random.RandomState(SEED)
    baris, ringkas = [], []
    for kat in KATEGORI:
        ids = [l.strip() for l in (Path(akar) / "Real" / kat / "splits" / "train.txt").read_text().splitlines() if l.strip()]
        n_awal = len(ids)
        ids = [i for i in ids if all((g, kat, i) in ada and (g, kat, i) not in buruk for g in ["Real"] + FAKE)]
        num = {i: int(i) for i in ids}
        blok = sorted({num[i] // LEBAR for i in ids})
        acak = rng.permutation(len(blok))
        peran_blok = {}
        for rank, bi in enumerate(acak):
            peran_blok[blok[bi]] = PERAN[int(rank * 10 / len(blok))]
        buang_gap = 0
        for i in ids:
            b = num[i] // LEBAR
            r = peran_blok[b]
            kiri = (num[i] % LEBAR) < TEPI and (b - 1) in peran_blok and peran_blok[b - 1] != r
            kanan = (num[i] % LEBAR) >= LEBAR - TEPI and (b + 1) in peran_blok and peran_blok[b + 1] != r
            if kiri or kanan:
                buang_gap += 1
                continue
            pid = f"{kat}/{i}"
            p = lambda g: f"{g}/{kat}/videos/{i}.mp4"
            baris.append((pid, "Real", 1, r, p("Real"), pid in v1_fake or v1[(v1.pair_id == pid) & (v1.generator == "Real")].shape[0] > 0))
            if r == "uji":
                for g in FAKE:
                    baris.append((pid, g, 0, r, p(g), False))
            else:
                g = v1_fake.get(pid) or FAKE[rng.randint(2)]
                baris.append((pid, g, 0, r, p(g), False))
        ringkas.append((kat, n_awal, len(ids), len(blok), buang_gap))
    man = pd.DataFrame(baris, columns=["pair_id", "generator", "label", "split", "path", "pernah_diekstrak"])
    # tandai video yang sudah punya fitur di v1 (path sama)
    v1_path = set(v1.path)
    man["pernah_diekstrak"] = man.path.isin(v1_path)
    man.to_csv(keluar, index=False)
    baru = man[~man.pernah_diekstrak].drop(columns="pernah_diekstrak")
    baru.to_csv(keluar_baru, index=False)
    print("kategori | pasangan_pool | setelah_pengecualian | jumlah_blok | dibuang_gap")
    for r in ringkas:
        print(" | ".join(map(str, r)))
    pa = man[man.generator == "Real"].groupby("split").size()
    print("pasangan per peran:", pa.to_dict(), "total", int(pa.sum()))
    print("video per peran x generator:")
    print(man.groupby(["split", "generator"]).size().unstack(fill_value=0))
    print(f"video total {len(man)}; sudah punya fitur {int(man.pernah_diekstrak.sum())}; perlu encode+ekstrak (per CRF) {len(baru)}")
    print("perlu per generator:", baru.groupby("generator").size().to_dict())
    print("pasangan terpakai v1 per peran:", man[man.pernah_diekstrak & (man.generator == "Real")].groupby("split").size().to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:6])
