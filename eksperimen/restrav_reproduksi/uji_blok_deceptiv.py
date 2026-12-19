"""Paket B (docs/18): uji pada blok klip yang belum dipakai. Replikasi desain docs/14 pada manifes blok B.

Peran latih/val/uji dari manifes (blok nomor lebar 30, gap >= 11). Seleksi hanya pada val CRF 0+35; CRF 45 tidak dipakai melatih/memilih.
Bootstrap = resampel blok (lebar 30 primer; 60 dan pasangan sebagai sensitivitas).
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from uji_konsistensi_deceptiv import CS, LAMS, LEVELS, latih_pasang, skor_ai  # noqa: E402
from uji_probe_deceptiv import N_BOOT, SEED_BOOT, SEEDS  # noqa: E402

SPEC = {"M1c": ("c", "ft", "ft"), "M1a": ("a", "ft", "ft"),
        "K1c_skor24": ("c", "ft", "frames"), "K1a_skor24": ("a", "ft", "frames"),
        "K2c_embed24": ("c", "mean", "mean"), "K2a_embed24": ("a", "mean", "mean"),
        "K3a_crf35saja": ("35", "ft", "ft"), "K3b_campuran1": ("mix", "ft", "ft")}
LV_FILE = {"crf0": "00", "crf35": "35", "crf45": "45"}


def muat_level(man, fdir, lv):
    paths = {}
    for pref in ("deceptiv_seragam", "deceptiv_blokB"):
        p = Path(fdir) / f"{pref}_crf{LV_FILE[lv]}.h5"
        if not p.exists():
            continue
        with h5py.File(p, "r") as f:
            ps = [x.decode() if isinstance(x, bytes) else x for x in f["path"][:]]
            feat, cls = f["features"][:].astype(np.float32), f["cls"][:].astype(np.float32)
        for i, q in enumerate(ps):
            paths.setdefault(q, (feat[i], cls[i]))
    miss = [q for q in man.path if q not in paths]
    assert not miss, f"{lv}: {len(miss)} video tanpa fitur, contoh {miss[:3]}"
    F = np.stack([paths[q][0] for q in man.path])
    C = np.stack([paths[q][1] for q in man.path])
    assert np.isfinite(F).all() and np.isfinite(C).all()
    return F, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fitur-dir", required=True)
    ap.add_argument("--kstar", default="", help="kandidat terpilih paket A (kosong = tanpa K*)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    epochs, seeds, n_boot, lams = (1, [0], 20, [1.0]) if a.smoke else (10, SEEDS, N_BOOT, LAMS)

    man = pd.read_csv(a.manifest).reset_index(drop=True)
    man["ai"] = 1 - man.label
    F, CLS = {}, {}
    for lv in LEVELS:
        F[lv], CLS[lv] = muat_level(man, a.fitur_dir, lv)
    FT = {lv: CLS[lv][:, 12, :] for lv in LEVELS}
    MEAN = {lv: CLS[lv].mean(1) for lv in LEVELS}
    tr, va, te = (man.split == "latih").values, (man.split == "val").values, (man.split == "uji").values
    ai, y = man.ai.values, man.label.values
    vm = va
    print(f"latih {tr.sum()} video, val {va.sum()}, uji {te.sum()}; pasangan uji {man[te].pair_id.nunique()}", flush=True)

    P = {}
    m0, s0 = F["crf0"][tr].mean(0, keepdims=True), F["crf0"][tr].std(0, keepdims=True) + 1e-8
    pool = np.vstack([F["crf0"][tr], F["crf35"][tr]])
    mp, sp = pool.mean(0, keepdims=True), pool.std(0, keepdims=True) + 1e-8
    N0 = {lv: ((F[lv] - m0) / s0).astype(np.float32) for lv in LEVELS}
    NP = {lv: ((F[lv] - mp) / sp).astype(np.float32) for lv in LEVELS}

    def rata(fit, N):
        res = {lv: np.zeros(len(man)) for lv in LEVELS}
        for sd in seeds:
            mdl = fit(sd)
            for lv in LEVELS:
                res[lv] += skor_ai(mdl, N[lv], a.device) / len(seeds)
        return res

    P["A0_bersih"] = rata(lambda sd: latih_pasang(N0["crf0"][tr], N0["crf35"][tr], y[tr], sd, a.device, 0.0, False, epochs), N0)
    P["A1_augmentasi"] = rata(lambda sd: latih_pasang(NP["crf0"][tr], NP["crf35"][tr], y[tr], sd, a.device, 0.0, True, epochs), NP)

    def val_auc(res):
        return float(np.mean([roc_auc_score(ai[vm], res[lv][vm]) for lv in ("crf0", "crf35")]))

    cand = {lam: rata(lambda sd, lam=lam: latih_pasang(NP["crf0"][tr], NP["crf35"][tr], y[tr], sd, a.device, lam, True, epochs), NP) for lam in lams}
    skor_val = {lam: val_auc(k) for lam, k in cand.items()}
    lam_pilih = min([l for l in lams if skor_val[l] == max(skor_val.values())])
    P["A2_konsistensi"] = cand[lam_pilih]
    print(f"lambda terpilih (val) {lam_pilih}: {skor_val}", flush=True)

    rng_mix = np.random.RandomState(0)
    mix_pilih = rng_mix.randint(0, 2, size=len(man))

    def feat(kind, lv):
        return {"ft": FT[lv], "mean": MEAN[lv]}[kind]

    def train_set(mode, kind, idx):
        if mode == "c":
            return feat(kind, "crf0")[idx], ai[idx]
        if mode == "35":
            return feat(kind, "crf35")[idx], ai[idx]
        if mode == "a":
            return np.vstack([feat(kind, "crf0")[idx], feat(kind, "crf35")[idx]]), np.concatenate([ai[idx], ai[idx]])
        return np.where((mix_pilih[idx] == 0)[:, None], feat(kind, "crf0")[idx], feat(kind, "crf35")[idx]), ai[idx]

    def skorer(sc, lr, ks):
        def f(lv):
            if ks == "frames":
                return lr.predict_proba(sc.transform(CLS[lv].reshape(-1, CLS[lv].shape[2])))[:, 1].reshape(len(man), -1).mean(1)
            return lr.predict_proba(sc.transform(feat(ks, lv)))[:, 1]
        return f

    def fit_spec(name):
        mode, kt, ks = SPEC[name]
        Xtr, ytr = train_set(mode, kt, np.where(tr)[0])
        sc = StandardScaler().fit(Xtr)
        Z = sc.transform(Xtr)
        best = None
        for c in CS:
            lr = LogisticRegression(C=c, max_iter=2000).fit(Z, ytr)
            f = skorer(sc, lr, ks)
            v = np.mean([roc_auc_score(ai[vm], f(lv)[vm]) for lv in ("crf0", "crf35")])
            if best is None or v > best[0]:
                best = (v, c, f)
        return best[2], best[1]

    names = ["M1c", "M1a"] + ([a.kstar] if a.kstar else [])
    Cs = {}
    for nm in names:
        f, c = fit_spec(nm)
        P[nm] = {lv: f(lv) for lv in LEVELS}
        Cs[nm] = c
    methods = list(P)
    np.savez_compressed(out / "skor.npz", **{f"{m}|{lv}": P[m][lv] for m in methods for lv in LEVELS})

    dt = man[te].copy()
    dt["kat"] = dt.pair_id.str.split("/").str[0]
    dt["nomor"] = dt.pair_id.str.split("/").str[1].astype(int)
    # AMANDEMEN (sebelum ada angka B; docs/18 s4a): unit bootstrap primer = rantai nomor selisih <= 5 (seperti paket A);
    # sensitivitas = blok peran lebar 30 (hanya ~19 unit: kasar) dan pasangan.
    blok_id, nb = {}, 0
    for k, g in dt.groupby("kat"):
        prev = None
        for n in sorted(set(g.nomor)):
            if prev is None or n - prev > 5:
                nb += 1
            blok_id[(k, n)] = nb
            prev = n
    dt["rantai"] = [blok_id[(k, n)] for k, n in zip(dt.kat, dt.nomor)]
    grupos = {"pasangan": [v.index.values for _, v in dt.groupby("pair_id")],
              "rantai": [v.index.values for _, v in dt.groupby("rantai")],
              "blok30": [v.index.values for _, v in dt.groupby([dt.kat, dt.nomor // 30])]}
    print({k: len(v) for k, v in grupos.items()}, flush=True)
    sets = {"dalam_gabungan": ["HunyuanVideo", "Open-Sora"], "dalam_Hunyuan": ["HunyuanVideo"], "dalam_OpenSora": ["Open-Sora"]}

    def aucs(idx):
        sub = man.loc[idx]
        res = {}
        for s, gens in sets.items():
            ss = sub[((sub.generator == "Real") | sub.generator.isin(gens)).values]
            ii = ss.index.values
            for m in methods:
                for lv in LEVELS:
                    res[(m, s, lv)] = roc_auc_score(ss.ai.values, P[m][lv][ii])
        return res

    titik = aucs(man[te].index.values)
    boots = {}
    for nama, grp in grupos.items():
        r = np.random.RandomState(SEED_BOOT)
        boots[nama] = [aucs(np.concatenate([grp[j] for j in r.randint(0, len(grp), size=len(grp))])) for _ in range(n_boot)]
        print(f"bootstrap {nama} selesai", flush=True)
    pd.DataFrame([{"metode": m, "uji": s, "level": lv, "auroc": v} for (m, s, lv), v in titik.items()]).to_csv(out / "auroc.csv", index=False)

    kontras = []

    def tambah(jenis, A, lvA, B, lvB, s):
        row = {"jenis": jenis, "A": f"{A}@{lvA}", "B": f"{B}@{lvB}", "uji": s, "selisih": titik[(A, s, lvA)] - titik[(B, s, lvB)]}
        for nama in boots:
            v = np.array([b[(A, s, lvA)] - b[(B, s, lvB)] for b in boots[nama]])
            row[f"ci_{nama}_bawah"], row[f"ci_{nama}_atas"] = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
        kontras.append(row)

    A0, A1, A2 = "A0_bersih", "A1_augmentasi", "A2_konsistensi"
    for s in sets:
        tambah("PB1 A1-A0", A1, "crf45", A0, "crf45", s)
        tambah("PB2 A0 crf45-crf0", A0, "crf45", A0, "crf0", s)
        tambah("PB3 A1-M1c", A1, "crf45", "M1c", "crf45", s)
        tambah("sek A2-A1", A2, "crf45", A1, "crf45", s)
        tambah("sek A2-M1a", A2, "crf45", "M1a", "crf45", s)
        tambah("sek M1c crf45-crf0", "M1c", "crf45", "M1c", "crf0", s)
        tambah("sek A1-A0 crf35", A1, "crf35", A0, "crf35", s)
        if a.kstar:
            tambah(f"sek {a.kstar}-M1c crf45", a.kstar, "crf45", "M1c", "crf45", s)
            tambah(f"sek {a.kstar}-M1c crf0", a.kstar, "crf0", "M1c", "crf0", s)
    ks = pd.DataFrame(kontras)
    ks.to_csv(out / "kontras.csv", index=False)
    with open(out / "konfigurasi.json", "w") as f:
        json.dump({"seeds": seeds, "epochs": epochs, "n_boot": n_boot, "lambda_terpilih": lam_pilih, "auroc_val_per_lambda": {str(k): v for k, v in skor_val.items()},
                   "C": Cs, "kstar": a.kstar, "unit": {k: len(v) for k, v in grupos.items()}, "smoke": a.smoke}, f, indent=1)
    if a.smoke:
        print("smoke ok: alur lengkap berjalan (tanpa angka).")
        return

    # ---------- penerapan aturan terdaftar (docs/18 bagian 4) ----------
    def ok(row, kind, W):
        lo, hi = row[f"ci_{W}_bawah"], row[f"ci_{W}_atas"]
        if kind == "pos":
            return row.selisih >= 0.03 and lo > 0
        return row.selisih <= -0.03 and hi < 0

    print("\n=== ATURAN TERDAFTAR (uji dalam_gabungan, CRF 45) ===")
    for jenis, kind in (("PB1 A1-A0", "pos"), ("PB2 A0 crf45-crf0", "neg"), ("PB3 A1-M1c", "neg")):
        r = ks[(ks.jenis == jenis) & (ks.uji == "dalam_gabungan")].iloc[0]
        oR, o30 = ok(r, kind, "rantai"), ok(r, kind, "blok30")
        status = "TERKONFIRMASI" if (oR and o30) else ("TIDAK TAHAN (gagal pada blok peran 30, hanya ~19 unit)" if oR else "TIDAK TERKONFIRMASI (tidak konklusif atau berlawanan)")
        print(f"{jenis}: selisih {r.selisih:+.4f}; CI rantai [{r.ci_rantai_bawah:+.4f}; {r.ci_rantai_atas:+.4f}]; blok30 [{r.ci_blok30_bawah:+.4f}; {r.ci_blok30_atas:+.4f}]; pasangan [{r.ci_pasangan_bawah:+.4f}; {r.ci_pasangan_atas:+.4f}] -> {status}")
    pd.set_option("display.width", 250)
    print(pd.DataFrame([{"metode": m, "uji": s, "level": lv, "auroc": v} for (m, s, lv), v in titik.items()]).pivot_table(index=["metode", "uji"], columns="level", values="auroc").round(4))
    print(ks.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
