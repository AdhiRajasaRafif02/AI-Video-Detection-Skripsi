"""Evaluasi pilot H1 sesuai docs/07 (pra-registrasi). Tidak ada keputusan yang dibuat di sini selain
yang tertulis di docs/07; skrip hanya menghitung dan melaporkan.

Alur:
  1. Muat model B0 (5 seed, dilatih di video source, split v2) dari --model-dir. CPU saja.
  2. Untuk tiap kondisi (source, CRF 0/10/20/30/40) muat fitur, ambil baris test yang dipakai.
  3. Pakai HANYA video yang ada di SEMUA kondisi (irisan); jumlah yang terbuang dilaporkan.
  4. Skor = rata-rata P(AI) = 1 - P(real) atas seed. Kelas positif = AI.
  5. Bootstrap berpasangan (2.000x): resampel di dalam tiap sumber, per kelompok (kolom `group`
     di split: YouTube ID untuk MSVD, per video untuk Sora/VEO3). Hitung AUROC semua kondisi pada
     indeks resampel yang SAMA, lalu selisih terhadap rujukan.
  6. Terapkan aturan keputusan docs/07 bagian 6 dan aturan rujukan bersyarat (Perubahan no. 3).
Keluaran: --out/hasil_h1.json, tabel csv, dan laporan teks hasil_h1.txt.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from train_b0 import MLP, baca_fitur, pilih_tau  # noqa: E402

HERE = Path(__file__).parent
IDX_MU_T = 17  # urutan fitur: d1..d7 (0-6), th1..th6 (7-12), mu_d, mn_d, mx_d, var_d (13-16), mu_t (17), ...
DELTA = 0.03


def muat_model(model_dir, seeds):
    ms = []
    for s in seeds:
        m = MLP()
        m.load_state_dict(torch.load(model_dir / f"model_seed{s}.pt", map_location="cpu"))
        m.eval()
        ms.append(m)
    return ms


def p_real(models, X):
    with torch.no_grad():
        xt = torch.from_numpy(X)
        return np.stack([torch.sigmoid(m(xt)).numpy().ravel() for m in models])  # [seed, n]


def auc(y, s):
    return roc_auc_score(y, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-h5", default=r"D:\Skripsi\data\fitur\comgenvid_asli.h5")
    ap.add_argument("--fitur-dir", default=r"D:\Skripsi\data\fitur")
    ap.add_argument("--reenc-root", default=r"D:\Skripsi\data\reenc")
    ap.add_argument("--model-dir", default=r"D:\Skripsi\data\hasil\b0_v2")
    ap.add_argument("--split", default=str(HERE / "split" / "comgenvid_split_v2.csv"))
    ap.add_argument("--crf", type=int, nargs="+", default=[0, 10, 20, 30, 40])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--rng", type=int, default=12345)
    ap.add_argument("--out", default=r"D:\Skripsi\data\hasil\h1")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = Path(args.model_dir)
    mean, std = np.load(md / "mean.npy"), np.load(md / "std.npy")
    models = muat_model(md, args.seeds)
    split_df = pd.read_csv(args.split)

    # --- muat semua kondisi
    paths = {"source": args.source_h5}
    for c in args.crf:
        p = Path(args.fitur_dir) / f"h1_crf{c:02d}.h5"
        if p.exists():
            paths[f"crf{c:02d}"] = str(p)
        else:
            print(f"[lewati] CRF {c}: {p} belum ada")
    data = {}
    for nama, p in paths.items():
        X, meta = baca_fitur(p, split_df)
        data[nama] = (X, meta)

    # --- tentukan tau dari VAL source (per seed), tidak diubah di kondisi lain
    Xs, ms = data["source"]
    va = ms.split.values == "val"
    pv = p_real(models, ((Xs[va] - mean) / std).astype(np.float32))
    taus = np.array([pilih_tau(ms.label.values[va], pv[i]) for i in range(len(models))])

    # --- irisan video test di semua kondisi
    test_sets = []
    for nama, (X, meta) in data.items():
        test_sets.append(set(meta.file_name[meta.split == "test"]))
    irisan = set.intersection(*test_sets)
    gabung = set.union(*test_sets)
    print(f"Video test: irisan {len(irisan)} dari gabungan {len(gabung)} (terbuang {len(gabung) - len(irisan)})")
    ref = ms[ms.split == "test"].set_index("file_name").loc[sorted(irisan)].reset_index()
    files = ref.file_name.tolist()
    y_ai = (ref.label.values == 0).astype(int)
    src = ref.source_model.values
    grp = ref.group.values

    S, MU, PR = {}, {}, {}
    for nama, (X, meta) in data.items():
        m2 = meta.set_index("file_name").loc[files]
        pos = meta.reset_index(drop=True).reset_index().set_index("file_name").loc[files, "index"].values
        Xn = ((X[pos] - mean) / std).astype(np.float32)
        pr = p_real(models, Xn)
        PR[nama] = pr
        S[nama] = 1 - pr.mean(axis=0)
        MU[nama] = X[pos, IDX_MU_T]
        assert (m2.label.values == ref.label.values).all()

    kond = list(data.keys())
    pairs = {"semua": np.ones(len(files), bool),
             "MSVD_vs_Sora": (src == "MSVD") | (src == "Sora"),
             "MSVD_vs_VEO3": (src == "MSVD") | (src == "VEO3")}

    # --- estimasi titik
    titik = {}
    for k in kond:
        r = {}
        for pn, sel in pairs.items():
            r[pn] = auc(y_ai[sel], S[k][sel])
        pred_ai = (PR[k] < taus[:, None]).mean(axis=0) >= 0.5  # suara mayoritas seed; tau per seed
        r["bal_acc"] = balanced_accuracy_score(y_ai, pred_ai.astype(int))
        r["mu_t_real"] = float(MU[k][y_ai == 0].mean())
        r["mu_t_ai"] = float(MU[k][y_ai == 1].mean())
        r["gap_mu_t"] = r["mu_t_real"] - r["mu_t_ai"]
        titik[k] = r

    # --- bootstrap berpasangan: cluster di dalam tiap sumber
    rng = np.random.default_rng(args.rng)
    cluster_idx = {}
    for s in sorted(set(src)):
        idx_s = np.where(src == s)[0]
        g = grp[idx_s]
        cluster_idx[s] = [idx_s[g == u] for u in pd.unique(g)]
    B = args.boot
    boot = {pn: {k: np.zeros(B) for k in kond} for pn in pairs}
    boot_gap = {k: np.zeros(B) for k in kond}
    for b in range(B):
        parts = []
        for s, cl in cluster_idx.items():
            pick = rng.integers(0, len(cl), size=len(cl))
            parts.append(np.concatenate([cl[i] for i in pick]))
        idx = np.concatenate(parts)
        yb, sb = y_ai[idx], src[idx]
        for pn in pairs:
            if pn == "semua":
                sel = np.ones(len(idx), bool)
            elif pn == "MSVD_vs_Sora":
                sel = (sb == "MSVD") | (sb == "Sora")
            else:
                sel = (sb == "MSVD") | (sb == "VEO3")
            for k in kond:
                boot[pn][k][b] = auc(yb[sel], S[k][idx][sel])
        for k in kond:
            m = MU[k][idx]
            boot_gap[k][b] = m[yb == 0].mean() - m[yb == 1].mean()

    def ci(a):
        return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

    L = []
    log = L.append
    log(f"Pilot H1: {len(files)} video test (irisan semua kondisi); {B} resampel bootstrap; seed model {args.seeds}")
    log(f"Komposisi: {dict(pd.Series(src).value_counts())}; kluster MSVD: {len(cluster_idx['MSVD'])}")
    log("tau per seed (dari val source): " + ", ".join(f"{t:.2f}" for t in taus))
    log("\n== AUROC per kondisi (titik [CI95 bootstrap]) ==")
    log(f"{'kondisi':8s} {'semua':>26s} {'MSVD vs Sora':>26s} {'MSVD vs VEO3':>26s} {'bal_acc':>8s}")
    for k in kond:
        cells = []
        for pn in pairs:
            lo, hi = ci(boot[pn][k])
            cells.append(f"{titik[k][pn]:.4f} [{lo:.4f},{hi:.4f}]")
        log(f"{k:8s} {cells[0]:>26s} {cells[1]:>26s} {cells[2]:>26s} {titik[k]['bal_acc']:8.4f}")

    # --- rujukan bersyarat (docs/07 Perubahan no. 3)
    d0 = None
    rujukan = "source"
    if "crf00" in kond:
        d0 = boot["semua"]["crf00"] - boot["semua"]["source"]
        lo0, hi0 = ci(d0)
        dalam = (lo0 > -0.01) and (hi0 < 0.01)
        rujukan = "source" if dalam else "crf00"
        log(f"\nKontrol pipeline: Δ(0) = AUROC(CRF0) - AUROC(source) = {titik['crf00']['semua'] - titik['source']['semua']:+.4f} "
            f"CI [{lo0:+.4f},{hi0:+.4f}] -> {'di dalam (-0,01,+0,01): rujukan = source' if dalam else 'TIDAK di dalam: rujukan = CRF 0'}")
    log(f"\n== Δ AUROC terhadap rujukan '{rujukan}' ==")
    hasil_delta = {}
    for pn in pairs:
        log(f"-- {pn}")
        for k in kond:
            if k in ("source", rujukan):
                continue
            d = boot[pn][k] - boot[pn][rujukan]
            lo, hi = ci(d)
            titik_d = titik[k][pn] - titik[rujukan][pn]
            hasil_delta[(pn, k)] = (titik_d, lo, hi)
            log(f"   {k}: Δ = {titik_d:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]")

    # --- keputusan H1 (docs/07 bagian 6) pada kondisi 'semua'
    kc = [k for k in kond if k.startswith("crf") and k not in ("crf00",) and k != rujukan]
    kc = sorted(kc)
    keputusan = "tidak dapat dinilai (CRF 40 belum ada)"
    mono = []
    if ("semua", "crf40") in hasil_delta:
        d40, lo40, hi40 = hasil_delta[("semua", "crf40")]
        # monotonik: tiap pelanggaran dianggap tidak melanggar jika CI selisih antar-CRF memuat 0
        urut = [k for k in ("crf10", "crf20", "crf30", "crf40") if k in kond]
        for a, b2 in zip(urut[:-1], urut[1:]):
            da = boot["semua"][a] - boot["semua"][rujukan]
            db = boot["semua"][b2] - boot["semua"][rujukan]
            beda = db - da
            ti = (titik[b2]["semua"] - titik[a]["semua"])
            lo_b, hi_b = ci(beda)
            melanggar = ti > 0 and lo_b > 0
            mono.append((a, b2, ti, lo_b, hi_b, melanggar))
        # docs/07 Perubahan 6: boleh paling banyak SATU pelanggaran (kenaikan titik AUROC antar CRF berurutan)
        # dan tidak boleh ada pelanggaran yang CI selisihnya seluruhnya > 0.
        n_langgar = sum(1 for m in mono if m[2] > 0)
        mono_ok = (n_langgar <= 1) and not any(m[5] for m in mono)
        if hi40 < -DELTA and mono_ok:
            keputusan = "H1 DIDUKUNG"
        elif lo40 > -DELTA and hi40 < DELTA:
            keputusan = "H1 TIDAK DIDUKUNG (B0 stabil)"
        else:
            keputusan = "TIDAK KONKLUSIF"
        log(f"\n== Keputusan H1 (δ = {DELTA}) ==  Δ(40) = {d40:+.4f} CI [{lo40:+.4f},{hi40:+.4f}]  ->  {keputusan}")
        for a, b2, ti, lo_b, hi_b, melanggar in mono:
            log(f"   monotonik {a}->{b2}: perubahan AUROC {ti:+.4f}, CI selisih [{lo_b:+.4f},{hi_b:+.4f}], kenaikan={ti > 0}, signifikan={melanggar}")
        log(f"   jumlah kenaikan titik = {n_langgar} (batas 1); monotonik terpenuhi = {mono_ok}")
    log("\n== Mean curvature (mu_t, derajat): real vs AI dan gap (real - AI) ==")
    for k in kond:
        lo, hi = ci(boot_gap[k])
        log(f"{k:8s} real {titik[k]['mu_t_real']:.2f}  AI {titik[k]['mu_t_ai']:.2f}  gap {titik[k]['gap_mu_t']:+.2f} [{lo:+.2f},{hi:+.2f}]")

    # --- bitrate per kelas
    log("\n== Bitrate keluaran (Mbps), rata-rata per sumber ==")
    rows = []
    for c in args.crf:
        lp = Path(args.reenc_root) / f"crf{c:02d}" / "log_encode.csv"
        if lp.exists():
            d = pd.read_csv(lp)
            d = d[d.status == "ok"]
            rows.append(d.groupby("source_model")[["src_mbps", "out_mbps"]].mean().assign(crf=c))
    if rows:
        bt = pd.concat(rows).reset_index()
        log(bt.pivot(index="source_model", columns="crf", values="out_mbps").round(2).to_string())
        sm = bt[bt.crf == bt.crf.iloc[0]].set_index("source_model").src_mbps.round(2).to_dict()
        log(f"bitrate source: {sm}")
        bt.to_csv(out / "bitrate.csv", index=False)

    txt = "\n".join(L)
    print(txt)
    (out / "hasil_h1.txt").write_text(txt, encoding="utf-8")
    pd.DataFrame({k: {**{pn: titik[k][pn] for pn in pairs}, "bal_acc": titik[k]["bal_acc"],
                      "mu_t_real": titik[k]["mu_t_real"], "mu_t_ai": titik[k]["mu_t_ai"]} for k in kond}).T.to_csv(out / "titik.csv")
    pd.DataFrame([{"pasangan": pn, "kondisi": k, "delta": v[0], "lo": v[1], "hi": v[2]}
                  for (pn, k), v in hasil_delta.items()]).to_csv(out / "delta.csv", index=False)
    json.dump({"rujukan": rujukan, "keputusan": keputusan, "n_video": len(files), "boot": B}, open(out / "hasil_h1.json", "w"), indent=2)


if __name__ == "__main__":
    main()
