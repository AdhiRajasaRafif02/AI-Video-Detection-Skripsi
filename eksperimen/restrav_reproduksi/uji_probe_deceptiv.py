"""Probe tahap 1 pada subset DecepTIV (aturan di docs/10, dikunci sebelum fitur ada).

Latih: Real vs {HunyuanVideo, Open-Sora} (split train), threshold/pemilihan C dari val saja.
Uji (test, tidak dipakai memilih apa pun):
  dalam-generator : Real vs HunyuanVideo, Real vs Open-Sora, gabungan
  lintas-generator: Real vs Veo3-T2V (generator komersial yang tidak ada di train)
Metode (skor kelas positif = AI = 1 - P(real)):
  M0 metadata   : gradient boosting pada fps, lebar, tinggi, aspek, durasi, bitrate, jml_frame
  M1 satu-frame : regresi logistik pada CLS frame ke-12 (tengah)
  M2 B0         : 21 fitur ReStraV (CLS+patch), MLP protokol train_b0.py, 5 seed
  M3 B0-acak    : sama, tetapi urutan frame diacak (latih dan uji)
  M4 B0-CLS     : 21 fitur dari CLS saja
  M5 B0-CLS-acak: idem, urutan diacak
Bootstrap berpasangan atas pair_id (2.000 resampel, seed 12345) untuk AUROC dan selisih
M2-M1, M2-M3, M4-M5.
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import restrav_lokal as rl  # noqa: E402
from train_b0 import latih, skor  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
N_BOOT, SEED_BOOT = 2000, 12345
TEST_SET = {
    "dalam_Hunyuan": ["HunyuanVideo"], "dalam_OpenSora": ["Open-Sora"],
    "dalam_gabungan": ["HunyuanVideo", "Open-Sora"], "lintas_Veo3": ["Veo3-T2V"],
}


def muat(h5, meta_csv):
    with h5py.File(h5, "r") as f:
        d = pd.DataFrame({k: [x.decode() if isinstance(x, bytes) else x for x in f[k][:]]
                          for k in ("path", "generator", "split", "pair_id")})
        d["label"] = f["label"][:]
        X = {"b0": f["features"][:].astype(np.float32), "b0_acak": f["features_acak"][:].astype(np.float32)}
        cls = f["cls"][:].astype(np.float32)
        perm = f["perm"][:].astype(np.int64)
    meta = pd.read_csv(meta_csv, dtype={"id": str})
    d = d.merge(meta[["path", "fps", "lebar", "tinggi", "durasi", "jml_frame", "bitrate"]], on="path", how="left",
                validate="one_to_one")
    d["ai"] = 1 - d.label
    with torch.no_grad():
        X["cls"] = rl.features_from_Z(torch.from_numpy(cls)).numpy().astype(np.float32)
        cls_p = np.take_along_axis(cls, perm[:, :, None], axis=1)
        X["cls_acak"] = rl.features_from_Z(torch.from_numpy(cls_p)).numpy().astype(np.float32)
    X["frame_tengah"] = cls[:, 12, :]
    return d, X


def metadata_X(d):
    return np.column_stack([d.fps, d.lebar, d.tinggi, d.lebar / d.tinggi, d.durasi,
                            np.log1p(d.bitrate.fillna(0)), d.jml_frame])


def mlp_skor_ai(Xf, d, device):
    """Rata-rata 5 seed; kembalikan skor AI [N] untuk SEMUA baris (latih di train)."""
    tr, va = (d.split == "train").values, (d.split == "val").values
    mean, std = Xf[tr].mean(0, keepdims=True), Xf[tr].std(0, keepdims=True) + 1e-8
    Xn = ((Xf - mean) / std).astype(np.float32)
    ps, per_seed = [], []
    for s in SEEDS:
        model, _ = latih(Xn[tr], d.label.values[tr], s, device)
        p = 1 - skor(model, Xn, device)
        ps.append(p)
        per_seed.append(p)
    return np.mean(ps, axis=0), per_seed


def auroc_set(d, p, gens):
    te = (d.split == "test").values
    real = te & (d.generator == "Real").values
    fak = te & d.generator.isin(gens).values
    sel = real | fak
    return roc_auc_score(d.ai.values[sel], p[sel])


def boot(d, P, pasangan_selisih, seed=SEED_BOOT):
    """Bootstrap atas pair_id test. P: dict metode -> skor AI semua baris."""
    te = d[(d.split == "test")]
    pids = te.pair_id.unique()
    idx_by_pid = {k: v.index.values for k, v in te.groupby("pair_id")}
    rng = np.random.RandomState(seed)
    out = {(m, s): [] for m in P for s in TEST_SET}
    sel_out = {(a, b, s): [] for a, b in pasangan_selisih for s in TEST_SET}
    for _ in range(N_BOOT):
        pick = rng.choice(pids, size=len(pids), replace=True)
        idx = np.concatenate([idx_by_pid[k] for k in pick])
        sub = d.loc[idx]
        for s, gens in TEST_SET.items():
            m_ = (sub.generator == "Real") | sub.generator.isin(gens)
            ss = sub[m_]
            if ss.ai.nunique() < 2:
                continue
            aucs = {m: roc_auc_score(ss.ai.values, P[m][ss.index.values]) for m in P}
            for m in P:
                out[(m, s)].append(aucs[m])
            for a, b in pasangan_selisih:
                sel_out[(a, b, s)].append(aucs[a] - aucs[b])
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return ({k: ci(v) for k, v in out.items()}, {k: ci(v) for k, v in sel_out.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--meta", default=r"D:\Skripsi\data\deceptiv\metadata_video.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fusi", action="store_true", help="tambah M6 (CLS frame + 21 fitur) dan M7 (idem, fitur diacak); docs/11")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d, X = muat(a.h5, a.meta)
    tr, va = (d.split == "train").values, (d.split == "val").values
    print(d.groupby(["split", "generator"]).size().unstack(fill_value=0))
    P = {}

    # M0 metadata
    Xm = metadata_X(d)
    gb = HistGradientBoostingClassifier(random_state=0).fit(Xm[tr], d.ai.values[tr])
    P["M0_metadata"] = gb.predict_proba(Xm)[:, 1]
    # M1 satu-frame (C dipilih dari val)
    sc = StandardScaler().fit(X["frame_tengah"][tr])
    Xs = sc.transform(X["frame_tengah"])
    terbaik = None
    for C in [0.001, 0.01, 0.1, 1.0]:
        lr = LogisticRegression(C=C, max_iter=2000).fit(Xs[tr], d.ai.values[tr])
        v = roc_auc_score(d.ai.values[va], lr.predict_proba(Xs[va])[:, 1])
        if terbaik is None or v > terbaik[0]:
            terbaik = (v, C, lr)
    P["M1_satu_frame"] = terbaik[2].predict_proba(Xs)[:, 1]
    print(f"M1: C={terbaik[1]} AUROC val={terbaik[0]:.4f}")
    # M2..M5
    per_seed = {}
    for nama, key in [("M2_B0", "b0"), ("M3_B0_acak", "b0_acak"), ("M4_B0CLS", "cls"), ("M5_B0CLS_acak", "cls_acak")]:
        P[nama], per_seed[nama] = mlp_skor_ai(X[key], d, a.device)
        print(f"{nama} selesai")

    if a.fusi:
        for nama, kunci in [("M6_fusi", "b0"), ("M7_fusi_acak", "b0_acak")]:
            Xc = np.hstack([X["frame_tengah"], X[kunci]])
            sc2 = StandardScaler().fit(Xc[tr])
            Xn2 = sc2.transform(Xc)
            best = None
            for C in [0.001, 0.01, 0.1, 1.0]:
                lr = LogisticRegression(C=C, max_iter=3000).fit(Xn2[tr], d.ai.values[tr])
                v = roc_auc_score(d.ai.values[va], lr.predict_proba(Xn2[va])[:, 1])
                if best is None or v > best[0]:
                    best = (v, C, lr)
            P[nama] = best[2].predict_proba(Xn2)[:, 1]
            print(f"{nama}: C={best[1]} AUROC val={best[0]:.4f}")

    baris = []
    for m, p in P.items():
        for s, gens in TEST_SET.items():
            baris.append({"metode": m, "uji": s, "auroc": auroc_set(d, p, gens)})
    for m, lst in per_seed.items():
        for s, gens in TEST_SET.items():
            v = [auroc_set(d, p, gens) for p in lst]
            baris.append({"metode": m + "_perseed", "uji": s, "auroc": float(np.mean(v)), "sd": float(np.std(v, ddof=1))})
    hasil = pd.DataFrame(baris)
    selisih = [("M2_B0", "M1_satu_frame"), ("M2_B0", "M3_B0_acak"), ("M4_B0CLS", "M5_B0CLS_acak"),
               ("M2_B0", "M4_B0CLS")]
    if a.fusi:
        selisih += [("M6_fusi", "M1_satu_frame"), ("M6_fusi", "M7_fusi_acak"), ("M6_fusi", "M2_B0")]
    ci_auc, ci_sel = boot(d, P, selisih)
    hasil["ci_bawah"] = [ci_auc.get((r.metode, r.uji), (np.nan, np.nan))[0] for r in hasil.itertuples()]
    hasil["ci_atas"] = [ci_auc.get((r.metode, r.uji), (np.nan, np.nan))[1] for r in hasil.itertuples()]
    hasil.to_csv(out / "auroc.csv", index=False)
    sel_rows = []
    for (a_, b_, s), (lo, hi) in ci_sel.items():
        pt = auroc_set(d, P[a_], TEST_SET[s]) - auroc_set(d, P[b_], TEST_SET[s])
        sel_rows.append({"A": a_, "B": b_, "uji": s, "selisih": pt, "ci_bawah": lo, "ci_atas": hi})
    pd.DataFrame(sel_rows).to_csv(out / "selisih.csv", index=False)
    pd.DataFrame({"path": d.path, "split": d.split, "generator": d.generator, **{k: v for k, v in P.items()}}
                 ).to_csv(out / "skor_ai.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== AUROC test (CI95 bootstrap atas pair_id) ===")
    pv = hasil[~hasil.metode.str.endswith("_perseed")].pivot(index="metode", columns="uji", values="auroc")
    print(pv.round(4))
    print("\nSelisih berpasangan:")
    print(pd.DataFrame(sel_rows).round(4).to_string(index=False))
    with open(out / "konfigurasi.json", "w") as f:
        json.dump({"seeds": SEEDS, "n_boot": N_BOOT, "seed_boot": SEED_BOOT, "C_terpilih": terbaik[1]}, f)


if __name__ == "__main__":
    main()
