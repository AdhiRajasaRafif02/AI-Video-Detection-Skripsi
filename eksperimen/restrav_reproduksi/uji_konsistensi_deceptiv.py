"""Uji konsistensi berpasangan asli-vs-H.264 untuk ReStraV (aturan di docs/14, dikunci sebelum hasil).

A0 bersih (CRF 0), A1 augmentasi-saja (CRF 0 + CRF 35, lam=0), A2 konsistensi (lam dari val).
Kontrol satu frame: M1c (CRF 0), M1a (CRF 0 + CRF 35). Uji pada CRF 0, 35, 45 (45 tidak pernah dipakai melatih/memilih).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from train_b0 import MLP  # noqa: E402
from uji_probe_deceptiv import N_BOOT, SEED_BOOT, SEEDS, TEST_SET, muat  # noqa: E402

LAMS = [0.1, 1.0, 10.0]
CS = [0.001, 0.01, 0.1, 1.0]
LEVELS = ["crf0", "crf35", "crf45"]
EPS = 1e-6


def kl_bern(a, b):
    a = a.clamp(EPS, 1 - EPS)
    b = b.clamp(EPS, 1 - EPS)
    return a * torch.log(a / b) + (1 - a) * torch.log((1 - a) / (1 - b))


def latih_pasang(X0, X35, y, seed, device, lam, pakai35, epochs, batch=32, lr=1e-3):
    """y = label (1 = real). Bobot kelas seperti train_b0.latih. Batch = pasangan (x0, x35)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n, n1 = len(y), int(y.sum())
    w = np.where(y == 1, n / (2 * n1), n / (2 * (n - n1))).astype(np.float32)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X0), torch.from_numpy(X35), torch.from_numpy(y).float(),
                                        torch.from_numpy(w))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, generator=gen)
    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(epochs):
        model.train()
        for x0, x35, yb, wb in dl:
            x0, x35 = x0.to(device), x35.to(device)
            yb, wb = yb.to(device).unsqueeze(1), wb.to(device).unsqueeze(1)
            opt.zero_grad()
            l0 = model(x0)
            loss = (crit(l0, yb) * wb).mean()
            if pakai35:
                l35 = model(x35)
                loss = loss + (crit(l35, yb) * wb).mean()
                if lam > 0:
                    p0, p35 = torch.sigmoid(l0).detach(), torch.sigmoid(l35)   # stop-gradient pada sisi bersih
                    loss = loss + lam * (kl_bern(p0, p35) + kl_bern(p35, p0)).mean()
            loss.backward()
            opt.step()
    return model


def skor_ai(model, X, device):
    model.eval()
    with torch.no_grad():
        return 1 - torch.sigmoid(model(torch.from_numpy(X).to(device))).cpu().numpy().ravel()


def auc_set(d, p, mask_split, gens):
    m = mask_split & ((d.generator == "Real") | d.generator.isin(gens)).values
    return roc_auc_score(d.ai.values[m], p[m])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5-crf0", required=True)
    ap.add_argument("--h5-crf35", required=True)
    ap.add_argument("--h5-crf45", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="uji alur kode saja (1 epoch, 1 seed, 20 bootstrap); tidak mencetak AUROC")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    epochs, seeds, n_boot, lams = (1, [0], 20, [1.0]) if a.smoke else (10, SEEDS, N_BOOT, LAMS)

    D, X = {}, {}
    for lv, p in zip(LEVELS, [a.h5_crf0, a.h5_crf35, a.h5_crf45]):
        D[lv], X[lv] = muat(p, a.meta)
    d = D["crf0"]
    for lv in LEVELS[1:]:
        assert (D[lv].path.values == d.path.values).all() and (D[lv].split.values == d.split.values).all() \
            and (D[lv].label.values == d.label.values).all(), f"urutan/label/split {lv} berbeda"
    tr = (d.split == "train").values
    va = (d.split == "val").values
    te = (d.split == "test").values
    y = d.label.values
    ai = d.ai.values
    val_gens = ["HunyuanVideo", "Open-Sora"]

    def val_auc(p_by_level):
        return float(np.mean([auc_set(d, p_by_level[lv], va, val_gens) for lv in ("crf0", "crf35")]))

    F = {lv: X[lv]["b0"] for lv in LEVELS}
    P = {}  # metode -> {level: skor AI semua baris}

    # A0: normalisasi dari CRF 0 train
    m0, s0 = F["crf0"][tr].mean(0, keepdims=True), F["crf0"][tr].std(0, keepdims=True) + 1e-8
    N0 = {lv: ((F[lv] - m0) / s0).astype(np.float32) for lv in LEVELS}
    P["A0_bersih"] = {lv: np.zeros(len(d)) for lv in LEVELS}
    for sd in seeds:
        mdl = latih_pasang(N0["crf0"][tr], N0["crf35"][tr], y[tr], sd, a.device, 0.0, False, epochs)
        for lv in LEVELS:
            P["A0_bersih"][lv] += skor_ai(mdl, N0[lv], a.device) / len(seeds)
    print("A0 selesai", flush=True)

    # A1/A2: normalisasi dari gabungan CRF 0 dan CRF 35 train
    pool = np.vstack([F["crf0"][tr], F["crf35"][tr]])
    mp, sp = pool.mean(0, keepdims=True), pool.std(0, keepdims=True) + 1e-8
    NP = {lv: ((F[lv] - mp) / sp).astype(np.float32) for lv in LEVELS}

    def jalankan(lam):
        res = {lv: np.zeros(len(d)) for lv in LEVELS}
        for sd in seeds:
            mdl = latih_pasang(NP["crf0"][tr], NP["crf35"][tr], y[tr], sd, a.device, lam, True, epochs)
            for lv in LEVELS:
                res[lv] += skor_ai(mdl, NP[lv], a.device) / len(seeds)
        return res

    P["A1_augmentasi"] = jalankan(0.0)
    print("A1 selesai", flush=True)
    kandidat = {}
    for lam in lams:
        kandidat[lam] = jalankan(lam)
        print(f"A2 lam={lam} selesai", flush=True)
    skor_val = {lam: val_auc(k) for lam, k in kandidat.items()}
    lam_pilih = min([l for l in lams if skor_val[l] == max(skor_val.values())])
    P["A2_konsistensi"] = kandidat[lam_pilih]
    print(f"lambda terpilih (val): {lam_pilih}; AUROC val per lambda: {skor_val}", flush=True)

    # Kontrol satu frame
    def logit_fit(Ftr_list, ytr_list, val_levels):
        Xtr = np.vstack(Ftr_list)
        ytr = np.concatenate(ytr_list)
        sc = StandardScaler().fit(Xtr)
        best = None
        for C in CS:
            lr = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xtr), ytr)
            v = np.mean([roc_auc_score(ai[va & ((d.generator == "Real") | d.generator.isin(val_gens)).values],
                                       lr.predict_proba(sc.transform(Fv[lv][va & ((d.generator == "Real") | d.generator.isin(val_gens)).values]))[:, 1])
                         for lv in val_levels])
            if best is None or v > best[0]:
                best = (v, C, lr)
        lr = best[2]
        return {lv: lr.predict_proba(sc.transform(Fv[lv]))[:, 1] for lv in LEVELS}, best[1]

    Fv = {lv: X[lv]["frame_tengah"] for lv in LEVELS}
    P["M1c_satu_frame_bersih"], Cc = logit_fit([Fv["crf0"][tr]], [ai[tr]], ["crf0"])
    P["M1a_satu_frame_aug"], Ca = logit_fit([Fv["crf0"][tr], Fv["crf35"][tr]], [ai[tr], ai[tr]], ["crf0", "crf35"])
    print("satu frame selesai", flush=True)

    methods = list(P)
    te_idx = d[te].index.values
    idx_by_pid = {k: v.index.values for k, v in d[te].groupby("pair_id")}
    pids = np.array(list(idx_by_pid))

    def aucs(idx):
        sub = d.loc[idx]
        res = {}
        for s, gens in TEST_SET.items():
            sel = ((sub.generator == "Real") | sub.generator.isin(gens)).values
            ss = sub[sel]
            for m in methods:
                for lv in LEVELS:
                    res[(m, s, lv)] = roc_auc_score(ss.ai.values, P[m][lv][ss.index.values])
        return res

    titik = aucs(te_idx)
    rng = np.random.RandomState(SEED_BOOT)
    boots = [aucs(np.concatenate([idx_by_pid[k] for k in rng.choice(pids, size=len(pids), replace=True)]))
             for _ in range(n_boot)]

    def ci(f):
        v = np.array([f(b) for b in boots])
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    rows = []
    for (m, s, lv), v in titik.items():
        lo, hi = ci(lambda b, k=(m, s, lv): b[k])
        rows.append({"metode": m, "uji": s, "level": lv, "auroc": v, "ci_bawah": lo, "ci_atas": hi})
    pd.DataFrame(rows).to_csv(out / "auroc.csv", index=False)

    sel = []

    def tambah(jenis, A, lvA, B, lvB, s):
        f = lambda b: b[(A, s, lvA)] - b[(B, s, lvB)]
        lo, hi = ci(f)
        sel.append({"jenis": jenis, "A": f"{A}@{lvA}", "B": f"{B}@{lvB}", "uji": s,
                    "selisih": titik[(A, s, lvA)] - titik[(B, s, lvB)], "ci_bawah": lo, "ci_atas": hi})

    A0, A1, A2, Mc, Ma = "A0_bersih", "A1_augmentasi", "A2_konsistensi", "M1c_satu_frame_bersih", "M1a_satu_frame_aug"
    for s in TEST_SET:
        for m in methods:                                   # Delta kompresi per metode
            tambah("D0/Delta(crf45-crf0)", m, "crf45", m, "crf0", s)
        for lv in ("crf45", "crf35"):
            tambah(f"P1 A2-A1", A2, lv, A1, lv, s)
            tambah(f"P2 A1-A0", A1, lv, A0, lv, s)
            tambah(f"P2 A2-A0", A2, lv, A0, lv, s)
            tambah(f"P4 A2-M1a", A2, lv, Ma, lv, s)
            tambah(f"P4 A2-M1c", A2, lv, Mc, lv, s)
        tambah("P3 A2-A0 bersih", A2, "crf0", A0, "crf0", s)
        tambah("ruang_perbaikan M1a-M1c", Ma, "crf45", Mc, "crf45", s)
    sd_ = pd.DataFrame(sel)
    sd_.to_csv(out / "selisih.csv", index=False)
    with open(out / "konfigurasi.json", "w") as f:
        json.dump({"seeds": seeds, "epochs": epochs, "n_boot": n_boot, "lambda_terpilih": lam_pilih,
                   "auroc_val_per_lambda": {str(k): v for k, v in skor_val.items()}, "C_M1c": Cc, "C_M1a": Ca,
                   "smoke": a.smoke}, f, indent=1)
    if a.smoke:
        print("smoke ok: alur kode lengkap berjalan (tidak ada angka dicetak).")
        return
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).pivot_table(index=["metode", "uji"], columns="level", values="auroc").round(4))
    print(sd_.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
