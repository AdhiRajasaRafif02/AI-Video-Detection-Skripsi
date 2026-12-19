"""Latih pada fitur CRF 0, uji pada fitur CRF 0 dan CRF 35 (aturan di docs/12, dikunci sebelum hasil).

Metode: M1 satu frame, M2 B0, M3 B0-acak, M6 fusi, M7 fusi-acak. Semua pemilihan (normalisasi, C)
hanya dari CRF 0 train/val. Bootstrap berpasangan atas pair_id test (resampel sama untuk dua kondisi uji).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from train_b0 import latih, skor  # noqa: E402
from uji_probe_deceptiv import N_BOOT, SEED_BOOT, SEEDS, TEST_SET, muat  # noqa: E402

METODE = ["M1_satu_frame", "M2_B0", "M3_B0_acak", "M6_fusi", "M7_fusi_acak"]
Cs = [0.001, 0.01, 0.1, 1.0]


def fitur(X):
    return {"M1_satu_frame": X["frame_tengah"], "M2_B0": X["b0"], "M3_B0_acak": X["b0_acak"],
            "M6_fusi": np.hstack([X["frame_tengah"], X["b0"]]),
            "M7_fusi_acak": np.hstack([X["frame_tengah"], X["b0_acak"]])}


def latih_dan_prediksi(nama, F0, F35, d, device):
    tr, va = (d.split == "train").values, (d.split == "val").values
    y_ai = d.ai.values
    mean, std = F0[tr].mean(0, keepdims=True), F0[tr].std(0, keepdims=True) + 1e-8
    N0 = ((F0 - mean) / std).astype(np.float32)
    N35 = ((F35 - mean) / std).astype(np.float32)
    if nama in ("M2_B0", "M3_B0_acak"):
        p0, p35 = [], []
        for s in SEEDS:
            model, _ = latih(N0[tr], d.label.values[tr], s, device)
            p0.append(1 - skor(model, N0, device))
            p35.append(1 - skor(model, N35, device))
        return np.mean(p0, axis=0), np.mean(p35, axis=0), None
    best = None
    for C in Cs:
        lr = LogisticRegression(C=C, max_iter=3000).fit(N0[tr], y_ai[tr])
        v = roc_auc_score(y_ai[va], lr.predict_proba(N0[va])[:, 1])
        if best is None or v > best[0]:
            best = (v, C, lr)
    lr = best[2]
    return lr.predict_proba(N0)[:, 1], lr.predict_proba(N35)[:, 1], best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5-crf0", required=True)
    ap.add_argument("--h5-crf35", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d0, X0 = muat(a.h5_crf0, a.meta)
    d35, X35 = muat(a.h5_crf35, a.meta)
    assert (d0.path.values == d35.path.values).all() and (d0.split.values == d35.split.values).all() \
        and (d0.label.values == d35.label.values).all(), "urutan/label/split dua berkas tidak sama"
    F0, F35 = fitur(X0), fitur(X35)
    P0, P35 = {}, {}
    for m in METODE:
        P0[m], P35[m], C = latih_dan_prediksi(m, F0[m], F35[m], d0, a.device)
        print(f"{m} selesai (C={C})", flush=True)

    te = d0[d0.split == "test"]
    idx_by_pid = {k: v.index.values for k, v in te.groupby("pair_id")}
    pids = np.array(list(idx_by_pid))

    def auc_semua(idx):
        sub = d0.loc[idx]
        res = {}
        for s, gens in TEST_SET.items():
            sel = ((sub.generator == "Real") | sub.generator.isin(gens)).values
            ss = sub[sel]
            for m in METODE:
                for kond, P in (("crf0", P0), ("crf35", P35)):
                    res[(m, s, kond)] = roc_auc_score(ss.ai.values, P[m][ss.index.values])
        return res

    titik = auc_semua(te.index.values)
    rng = np.random.RandomState(SEED_BOOT)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(pids, size=len(pids), replace=True)
        boots.append(auc_semua(np.concatenate([idx_by_pid[k] for k in pick])))

    def ci(f):
        v = np.array([f(b) for b in boots])
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    rows = []
    for (m, s, k), v in titik.items():
        lo, hi = ci(lambda b: b[(m, s, k)])
        rows.append({"metode": m, "uji": s, "kondisi_uji": k, "auroc": v, "ci_bawah": lo, "ci_atas": hi})
    pd.DataFrame(rows).to_csv(out / "auroc.csv", index=False)

    sel = []
    for s in TEST_SET:
        for m in METODE:   # R1: Delta transfer
            f = lambda b, m=m, s=s: b[(m, s, "crf35")] - b[(m, s, "crf0")]
            lo, hi = ci(f)
            sel.append({"jenis": "delta_transfer(35-0)", "A": m, "B": "", "uji": s,
                        "selisih": titik[(m, s, "crf35")] - titik[(m, s, "crf0")], "ci_bawah": lo, "ci_atas": hi})
        for A, B in [("M2_B0", "M1_satu_frame"), ("M2_B0", "M3_B0_acak"),
                     ("M6_fusi", "M1_satu_frame"), ("M6_fusi", "M7_fusi_acak")]:   # R2, R3
            for k in ("crf0", "crf35"):
                f = lambda b, A=A, B=B, s=s, k=k: b[(A, s, k)] - b[(B, s, k)]
                lo, hi = ci(f)
                sel.append({"jenis": f"selisih_uji_{k}", "A": A, "B": B, "uji": s,
                            "selisih": titik[(A, s, k)] - titik[(B, s, k)], "ci_bawah": lo, "ci_atas": hi})
    sd = pd.DataFrame(sel)
    sd.to_csv(out / "selisih.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).pivot_table(index=["metode", "uji"], columns="kondisi_uji", values="auroc").round(4))
    print(sd.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
