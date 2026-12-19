"""Paket A (docs/18, aturan dikunci sebelum angka): kontrol pada fitur tersimpan, split v1.

Reproduksi docs/14 (gerbang) -> kandidat K1/K2/K3 -> kontrol paparan/normalisasi A1s/A0p -> deskriptif
(transfer Hunyuan<->Open-Sora, per kategori, sensitivitas bootstrap blok). Eksploratif; CRF 45 tidak dipakai melatih/memilih.
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from train_b0 import MLP  # noqa: E402
from uji_konsistensi_deceptiv import CS, LAMS, LEVELS, kl_bern, latih_pasang, skor_ai  # noqa: E402
from uji_probe_deceptiv import N_BOOT, SEED_BOOT, SEEDS, TEST_SET, muat  # noqa: E402

VAL_GENS = ["HunyuanVideo", "Open-Sora"]
REPRO = {("A0_bersih", "crf45"): 0.631, ("A1_augmentasi", "crf45"): 0.747, ("M1c", "crf45"): 0.847}
TOL = 0.005


def latih_salinan_acak(X0, X35, y, seed, device, epochs, batch=32, lr=1e-3):
    """A1s: tiap contoh latih menyumbang SATU salinan acak (CRF 0 atau 35) per langkah; tanpa suku konsistensi."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n, n1 = len(y), int(y.sum())
    w = np.where(y == 1, n / (2 * n1), n / (2 * (n - n1))).astype(np.float32)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X0), torch.from_numpy(X35), torch.from_numpy(y).float(), torch.from_numpy(w))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, generator=gen)
    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(epochs):
        model.train()
        for x0, x35, yb, wb in dl:
            pilih = (torch.rand(len(yb), generator=gen) < 0.5).unsqueeze(1)
            x = torch.where(pilih, x0, x35).to(device)
            yb, wb = yb.to(device).unsqueeze(1), wb.to(device).unsqueeze(1)
            opt.zero_grad()
            loss = (crit(model(x), yb) * wb).mean()
            loss.backward()
            opt.step()
    return model


def muat_cls(p):
    with h5py.File(p, "r") as f:
        return f["cls"][:].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5-crf0", required=True)
    ap.add_argument("--h5-crf35", required=True)
    ap.add_argument("--h5-crf45", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    epochs, seeds, n_boot, lams = (1, [0], 20, [1.0]) if a.smoke else (10, SEEDS, N_BOOT, LAMS)

    D, X, CLS = {}, {}, {}
    for lv, p in zip(LEVELS, [a.h5_crf0, a.h5_crf35, a.h5_crf45]):
        D[lv], X[lv] = muat(p, a.meta)
        CLS[lv] = muat_cls(p)
    d = D["crf0"]
    for lv in LEVELS[1:]:
        assert (D[lv].path.values == d.path.values).all() and (D[lv].split.values == d.split.values).all()
    tr, va, te = (d.split == "train").values, (d.split == "val").values, (d.split == "test").values
    ai = d.ai.values
    y = d.label.values
    vm = va & ((d.generator == "Real") | d.generator.isin(VAL_GENS)).values
    FT = {lv: CLS[lv][:, 12, :] for lv in LEVELS}
    MEAN = {lv: CLS[lv].mean(1) for lv in LEVELS}
    F = {lv: X[lv]["b0"] for lv in LEVELS}

    # ---------- MLP: A0, A1, A2 (docs/14), A1s, A0p ----------
    P = {}
    m0, s0 = F["crf0"][tr].mean(0, keepdims=True), F["crf0"][tr].std(0, keepdims=True) + 1e-8
    pool = np.vstack([F["crf0"][tr], F["crf35"][tr]])
    mp, sp = pool.mean(0, keepdims=True), pool.std(0, keepdims=True) + 1e-8
    N0 = {lv: ((F[lv] - m0) / s0).astype(np.float32) for lv in LEVELS}
    NP = {lv: ((F[lv] - mp) / sp).astype(np.float32) for lv in LEVELS}

    def rata(fit, N):
        res = {lv: np.zeros(len(d)) for lv in LEVELS}
        for sd in seeds:
            mdl = fit(sd)
            for lv in LEVELS:
                res[lv] += skor_ai(mdl, N[lv], a.device) / len(seeds)
        return res

    P["A0_bersih"] = rata(lambda sd: latih_pasang(N0["crf0"][tr], N0["crf35"][tr], y[tr], sd, a.device, 0.0, False, epochs), N0)
    P["A0p_normalisasi_gabungan"] = rata(lambda sd: latih_pasang(NP["crf0"][tr], NP["crf35"][tr], y[tr], sd, a.device, 0.0, False, epochs), NP)
    P["A1_augmentasi"] = rata(lambda sd: latih_pasang(NP["crf0"][tr], NP["crf35"][tr], y[tr], sd, a.device, 0.0, True, epochs), NP)
    P["A1s_paparan_sama"] = rata(lambda sd: latih_salinan_acak(NP["crf0"][tr], NP["crf35"][tr], y[tr], sd, a.device, epochs), NP)
    print("MLP A0/A0p/A1/A1s selesai", flush=True)

    def val_auc(res):
        return float(np.mean([roc_auc_score(ai[vm], res[lv][vm]) for lv in ("crf0", "crf35")]))

    cand = {lam: rata(lambda sd, lam=lam: latih_pasang(NP["crf0"][tr], NP["crf35"][tr], y[tr], sd, a.device, lam, True, epochs), NP) for lam in lams}
    skor_val = {lam: val_auc(k) for lam, k in cand.items()}
    lam_pilih = min([l for l in lams if skor_val[l] == max(skor_val.values())])
    P["A2_konsistensi"] = cand[lam_pilih]
    print(f"lambda terpilih (val) {lam_pilih}: {skor_val}", flush=True)

    # ---------- LR: M1c/M1a (docs/14) + kandidat K1, K2, K3a, K3b ----------
    rng_mix = np.random.RandomState(0)
    mix_pilih = rng_mix.randint(0, 2, size=len(d))    # 0 -> CRF 0, 1 -> CRF 35 (per video)

    def feat(kind, lv):
        return {"ft": FT[lv], "mean": MEAN[lv]}[kind]

    def train_set(mode, kind, idx):
        if mode == "c":
            return feat(kind, "crf0")[idx], ai[idx]
        if mode == "35":
            return feat(kind, "crf35")[idx], ai[idx]
        if mode == "a":
            return np.vstack([feat(kind, "crf0")[idx], feat(kind, "crf35")[idx]]), np.concatenate([ai[idx], ai[idx]])
        if mode == "mix":
            Xm = np.where((mix_pilih[idx] == 0)[:, None], feat(kind, "crf0")[idx], feat(kind, "crf35")[idx])
            return Xm, ai[idx]
        raise ValueError(mode)

    def skorer(sc, lr, kind_score):
        def f(lv):
            if kind_score == "frames":
                n = len(d)
                pr = lr.predict_proba(sc.transform(CLS[lv].reshape(-1, CLS[lv].shape[2])))[:, 1].reshape(n, -1)
                return pr.mean(1)
            return lr.predict_proba(sc.transform(feat(kind_score, lv)))[:, 1]
        return f

    SPEC = {"M1c": ("c", "ft", "ft"), "M1a": ("a", "ft", "ft"),
            "K1c_skor24": ("c", "ft", "frames"), "K1a_skor24": ("a", "ft", "frames"),
            "K2c_embed24": ("c", "mean", "mean"), "K2a_embed24": ("a", "mean", "mean"),
            "K3a_crf35saja": ("35", "ft", "ft"), "K3b_campuran1": ("mix", "ft", "ft")}

    def fit_spec(name, idx, C=None):
        mode, ktrain, kscore = SPEC[name]
        Xtr, ytr = train_set(mode, ktrain, idx)
        sc = StandardScaler().fit(Xtr)
        Z = sc.transform(Xtr)
        if C is not None:
            lr = LogisticRegression(C=C, max_iter=2000).fit(Z, ytr)
            return skorer(sc, lr, kscore), C
        best = None
        for c in CS:
            lr = LogisticRegression(C=c, max_iter=2000).fit(Z, ytr)
            f = skorer(sc, lr, kscore)
            v = np.mean([roc_auc_score(ai[vm], f(lv)[vm]) for lv in ("crf0", "crf35")])
            if best is None or v > best[0]:
                best = (v, c, f)
        return best[2], best[1]

    idx_tr = np.where(tr)[0]
    Cs, val_lr = {}, {}
    for name in SPEC:
        f, c = fit_spec(name, idx_tr)
        P[name] = {lv: f(lv) for lv in LEVELS}
        Cs[name] = c
        val_lr[name] = val_auc(P[name])
    print("LR selesai; val:", {k: round(v, 4) for k, v in val_lr.items()}, flush=True)
    kandidat_c = ["K1c_skor24", "K2c_embed24", "K3a_crf35saja", "K3b_campuran1"]
    kstar = max(kandidat_c, key=lambda k: val_lr[k])
    print("kandidat terpilih (val CRF 0+35):", kstar, flush=True)

    methods = list(P)
    np.savez_compressed(out / "skor.npz", **{f"{m}|{lv}": P[m][lv] for m in methods for lv in LEVELS})

    # ---------- reproduksi docs/14 (gerbang) ----------
    gab = TEST_SET["dalam_gabungan"]
    selg = te & ((d.generator == "Real") | d.generator.isin(gab)).values
    ren = {"A0_bersih": "A0_bersih", "A1_augmentasi": "A1_augmentasi", "M1c": "M1c"}
    gagal = []
    for (m, lv), tgt in REPRO.items():
        v = roc_auc_score(ai[selg], P[ren[m]][lv][selg])
        ok = abs(v - tgt) <= TOL
        if not a.smoke:
            print(f"reproduksi {m}@{lv}: {v:.4f} (docs/14 {tgt}) {'OK' if ok else 'MENYIMPANG'}", flush=True)
        if not ok:
            gagal.append((m, lv, v, tgt))
    if gagal and not a.smoke:
        print("GERBANG A0 GAGAL: berhenti sebelum analisis lain.")
        sys.exit(2)

    # ---------- bootstrap: pasangan dan blok (rantai nomor selisih <= 5 dalam kategori) ----------
    dt = d[te].copy()
    dt["kat"] = dt.pair_id.str.split("/").str[0]
    dt["nomor"] = dt.pair_id.str.split("/").str[1].astype(int)
    blok_id = {}
    nb = 0
    for k, g in dt.groupby("kat"):
        nums = sorted(set(g.nomor))
        prev = None
        for n in nums:
            if prev is None or n - prev > 5:
                nb += 1
            blok_id[(k, n)] = nb
            prev = n
    dt["blok"] = [blok_id[(k, n)] for k, n in zip(dt.kat, dt.nomor)]
    grp_pair = [v.index.values for _, v in dt.groupby("pair_id")]
    grp_blok = [v.index.values for _, v in dt.groupby("blok")]
    print(f"unit bootstrap: {len(grp_pair)} pasangan, {len(grp_blok)} blok (rantai selisih<=5)", flush=True)
    sets = {"dalam_gabungan": TEST_SET["dalam_gabungan"], "lintas_Veo3": TEST_SET["lintas_Veo3"]}

    def aucs(idx):
        sub = d.loc[idx]
        res = {}
        for s, gens in sets.items():
            ss = sub[((sub.generator == "Real") | sub.generator.isin(gens)).values]
            ii = ss.index.values
            for m in methods:
                for lv in LEVELS:
                    res[(m, s, lv)] = roc_auc_score(ss.ai.values, P[m][lv][ii])
        return res

    titik = aucs(d[te].index.values)
    rng = np.random.RandomState(SEED_BOOT)
    boots = {}
    for nama, grp in (("pasangan", grp_pair), ("blok", grp_blok)):
        r = np.random.RandomState(SEED_BOOT)
        boots[nama] = [aucs(np.concatenate([grp[j] for j in r.randint(0, len(grp), size=len(grp))])) for _ in range(n_boot)]
        print(f"bootstrap {nama} selesai", flush=True)

    rows = [{"metode": m, "uji": s, "level": lv, "auroc": v} for (m, s, lv), v in titik.items()]
    pd.DataFrame(rows).to_csv(out / "auroc.csv", index=False)

    kontras = []

    def tambah(jenis, A, lvA, B, lvB, s):
        t = titik[(A, s, lvA)] - titik[(B, s, lvB)]
        row = {"jenis": jenis, "A": f"{A}@{lvA}", "B": f"{B}@{lvB}", "uji": s, "selisih": t}
        for nama in boots:
            v = np.array([b[(A, s, lvA)] - b[(B, s, lvB)] for b in boots[nama]])
            row[f"ci_{nama}_bawah"], row[f"ci_{nama}_atas"] = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
        kontras.append(row)

    A0, A1, A2, A0p, A1s = "A0_bersih", "A1_augmentasi", "A2_konsistensi", "A0p_normalisasi_gabungan", "A1s_paparan_sama"
    for s in sets:
        for lv in ("crf45", "crf35"):
            tambah("P2 A1-A0", A1, lv, A0, lv, s)
            tambah("P1 A2-A1", A2, lv, A1, lv, s)
            tambah("P4 A2-M1a", A2, lv, "M1a", lv, s)
            tambah("PB3 A1-M1c", A1, lv, "M1c", lv, s)
            tambah("A3 A1s-A0", A1s, lv, A0, lv, s)
            tambah("A3 A1s-A1", A1s, lv, A1, lv, s)
            tambah("A3 A0p-A0", A0p, lv, A0, lv, s)
            for k in SPEC:
                if k.startswith("K"):
                    tambah(f"K {k}-M1c", k, lv, "M1c", lv, s)
        for m in methods:
            tambah("D0 crf45-crf0", m, "crf45", m, "crf0", s)
        for k in SPEC:
            if k.startswith("K"):
                tambah(f"K {k}-M1c", k, "crf0", "M1c", "crf0", s)
    ks = pd.DataFrame(kontras)
    ks.to_csv(out / "kontras.csv", index=False)

    # ---------- deskriptif: per kategori dan transfer ----------
    kat_rows = []
    for kat in ["Firefighter", "Soldier", "Weather"]:
        mk = te & (d.pair_id.str.startswith(kat + "/")).values & ((d.generator == "Real") | d.generator.isin(gab)).values
        for m in [A0, A1, "M1c", kstar]:
            for lv in LEVELS:
                kat_rows.append({"kategori": kat, "n_video": int(mk.sum()), "metode": m, "level": lv, "auroc": roc_auc_score(ai[mk], P[m][lv][mk])})
    pd.DataFrame(kat_rows).to_csv(out / "per_kategori.csv", index=False)

    tr_rows = []
    for g1, g2 in (("HunyuanVideo", "Open-Sora"), ("Open-Sora", "HunyuanVideo")):
        pid1 = set(d.pair_id[tr & (d.generator == g1).values])
        mtr = tr & (((d.generator == g1) | ((d.generator == "Real") & d.pair_id.isin(pid1))).values)
        ite = np.where(te & ((d.generator == "Real") | (d.generator == g2)).values)[0]
        itr = np.where(mtr)[0]
        # MLP A0 / A1 (hiperparameter tetap; tanpa seleksi)
        m0_, s0_ = F["crf0"][itr].mean(0, keepdims=True), F["crf0"][itr].std(0, keepdims=True) + 1e-8
        pl = np.vstack([F["crf0"][itr], F["crf35"][itr]])
        mp_, sp_ = pl.mean(0, keepdims=True), pl.std(0, keepdims=True) + 1e-8
        for nama, (mu, sg, aug) in {"A0": (m0_, s0_, False), "A1": (mp_, sp_, True)}.items():
            Nn = {lv: ((F[lv] - mu) / sg).astype(np.float32) for lv in LEVELS}
            sk = {lv: np.zeros(len(d)) for lv in LEVELS}
            for sd in seeds:
                mdl = latih_pasang(Nn["crf0"][itr], Nn["crf35"][itr], y[itr], sd, a.device, 0.0, aug, epochs)
                for lv in LEVELS:
                    sk[lv] += skor_ai(mdl, Nn[lv], a.device) / len(seeds)
            for lv in LEVELS:
                tr_rows.append({"latih": g1, "uji": g2, "metode": nama, "level": lv, "auroc": roc_auc_score(ai[ite], sk[lv][ite])})
        for nama in ("M1c", kstar):
            f, _ = fit_spec(nama, itr, C=Cs[nama])
            for lv in LEVELS:
                tr_rows.append({"latih": g1, "uji": g2, "metode": nama, "level": lv, "auroc": roc_auc_score(ai[ite], f(lv)[ite])})
        print(f"transfer {g1}->{g2} selesai (latih {len(itr)} video)", flush=True)
    pd.DataFrame(tr_rows).to_csv(out / "transfer.csv", index=False)

    with open(out / "konfigurasi.json", "w") as f:
        json.dump({"seeds": seeds, "epochs": epochs, "n_boot": n_boot, "lambda_terpilih": lam_pilih, "auroc_val_per_lambda": {str(k): v for k, v in skor_val.items()},
                   "C": Cs, "val_lr": val_lr, "kandidat_terpilih": kstar, "n_pasangan": len(grp_pair), "n_blok": len(grp_blok), "smoke": a.smoke}, f, indent=1)
    if a.smoke:
        print("smoke ok: alur lengkap berjalan (tanpa angka).")
        return
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(pd.DataFrame(rows).pivot_table(index=["metode", "uji"], columns="level", values="auroc").round(4))
    kk = ks[ks.jenis.str.startswith(("P", "A3", "PB3")) | (ks.jenis.str.startswith("K") & ks.A.str.startswith(kstar))]
    print(kk.round(4).to_string(index=False))
    print(ks[ks.jenis.str.startswith("D0") & (ks.uji == "dalam_gabungan")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
