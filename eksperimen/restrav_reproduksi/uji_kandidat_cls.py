"""Uji kandidat pembaca lintasan CLS (docs/09, pra-registrasi). Dijalankan SEKALI.

Tahap 1: latih C1..C4 x d{32,64} x 5 seed pada train; pilih berdasarkan AUROC val saja.
Tahap 2: untuk kandidat terpilih (+ Z0 dengan d yang sama) evaluasi di test: source dan CRF 0/10/20/30/40.
Bootstrap berpasangan vs B0 (model dan skor dari eval_h1.py). Tidak ada penyetelan setelah melihat test.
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
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_h1 import muat_model, p_real  # noqa: E402
from train_b0 import baca_fitur  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CRFS = [0, 10, 20, 30, 40]
KAND = ["C1", "C2", "C3", "C4"]
DS = [32, 64]
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 40


def baca_cls(h5_path, split_df):
    with h5py.File(h5_path, "r") as f:
        paths = [p.decode() if isinstance(p, bytes) else p for p in f["path"][:]]
        Z = f["cls"][:].astype(np.float32)
        F = f["features"][:].astype(np.float32)
        y = f["label"][:].astype(np.int64)
    d = pd.DataFrame({"file_name": paths, "label_h5": y})
    d["i"] = np.arange(len(d))
    m = d.merge(split_df, on="file_name", how="inner", validate="one_to_one")
    assert len(m) == len(d) and (m.label_h5 == m.label).all()
    m = m[m.dipakai.astype(bool)]
    assert np.isfinite(Z).all() and np.isfinite(F).all()
    return Z[m.i.values], F[m.i.values], m.drop(columns=["i", "label_h5"]).reset_index(drop=True)


def orde(Z):
    d1 = Z[:, 1:] - Z[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    return d1, d2


class Norm:
    """Normalisasi dari train saja: per kanal untuk z, d1, d2, dan per fitur untuk f21."""

    def __init__(self, Z, F):
        d1, d2 = orde(Z)
        self.s = {}
        for k, a in (("z", Z), ("d1", d1), ("d2", d2)):
            a2 = a.reshape(-1, a.shape[-1])
            self.s[k] = (a2.mean(0), a2.std(0) + 1e-6)
        self.f = (F.mean(0), F.std(0) + 1e-6)
        st = self.stat3(Z)
        self.t3 = (st.mean(0), st.std(0) + 1e-6)

    @staticmethod
    def stat3(Z):
        d1 = np.abs(Z[:, 1:] - Z[:, :-1])
        return np.concatenate([d1.mean(1), d1.std(1)], axis=1)

    def apply(self, Z, F):
        d1, d2 = orde(Z)
        n = lambda k, a: ((a - self.s[k][0]) / self.s[k][1]).astype(np.float32)
        return {"z": torch.from_numpy(n("z", Z)), "d1": torch.from_numpy(n("d1", d1)),
                "d2": torch.from_numpy(n("d2", d2)),
                "f": torch.from_numpy(((F - self.f[0]) / self.f[1]).astype(np.float32)),
                "t3": torch.from_numpy(((self.stat3(Z) - self.t3[0]) / self.t3[1]).astype(np.float32))}


class Pembaca(nn.Module):
    """Pooling mean+std atas waktu (tidak peka urutan, tanpa embedding posisi)."""

    def __init__(self, kand, d):
        super().__init__()
        self.k = kand
        self.uses = {"C1": ["d1", "d2"], "C2": ["z", "d1", "d2"], "C4": ["d1", "d2"], "Z0": ["z"], "C3": []}[kand]
        self.br = nn.ModuleDict({o: nn.Sequential(nn.LayerNorm(384), nn.Linear(384, d), nn.GELU()) for o in self.uses})
        dim = 2 * d * len(self.uses)
        if kand == "C4":
            dim += 21
        if kand == "C3":
            dim = 768
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, d), nn.GELU(), nn.Dropout(0.3), nn.Linear(d, 1))

    def forward(self, b):
        parts = []
        for o in self.uses:
            h = self.br[o](b[o])
            parts += [h.mean(1), h.std(1)]
        if self.k == "C4":
            parts.append(b["f"])
        if self.k == "C3":
            parts.append(b["t3"])
        return self.head(torch.cat(parts, 1))


def ke(b, idx=None):
    return {k: (v if idx is None else v[idx]).to(DEV) for k, v in b.items()}


@torch.no_grad()
def prob(model, B, bs=256):
    model.eval()
    n = len(B["f"])
    out = []
    for i in range(0, n, bs):
        idx = torch.arange(i, min(n, i + bs))
        out.append(torch.sigmoid(model(ke(B, idx))).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def latih(kand, d, seed, Btr, ytr, Bva, yva_ai):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Pembaca(kand, d).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    n, n1 = len(ytr), int(ytr.sum())
    w = torch.from_numpy(np.where(ytr == 1, n / (2 * n1), n / (2 * (n - n1))).astype(np.float32))
    yt = torch.from_numpy(ytr.astype(np.float32))
    crit = nn.BCEWithLogitsLoss(reduction="none")
    gen = torch.Generator().manual_seed(seed)
    best, best_state = -1, None
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            lo = model(ke(Btr, idx)).squeeze(1)
            loss = (crit(lo, yt[idx].to(DEV)) * w[idx].to(DEV)).mean()
            loss.backward()
            opt.step()
        a = roc_auc_score(yva_ai, 1 - prob(model, Bva))
        if a > best:
            best = a
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


def auc(y, s):
    return float(roc_auc_score(y, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=str(HERE / "split" / "comgenvid_split_v2.csv"))
    ap.add_argument("--out", default=r"D:\Skripsi\data\hasil\kandidat")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--rng", type=int, default=12345)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    L = []
    log = lambda s="": (L.append(s), print(s, flush=True))
    split_df = pd.read_csv(args.split)

    Zs, Fs, ms = baca_cls(r"D:\Skripsi\data\fitur\comgenvid_asli.h5", split_df)
    tr, va, te = (ms.split.values == k for k in ("train", "val", "test"))
    nm = Norm(Zs[tr], Fs[tr])
    B = nm.apply(Zs, Fs)
    sub = lambda m: {k: v[torch.from_numpy(np.where(m)[0])] for k, v in B.items()}
    Btr, Bva = sub(tr), sub(va)
    ytr = ms.label.values[tr]
    yva_ai = (ms.label.values[va] == 0).astype(int)

    # ---- Tahap 1: seleksi berdasar AUROC val saja
    log("== Tahap 1: AUROC val (rata-rata 5 seed, epoch terbaik per seed dipilih dari val) ==")
    val, model_simpan = {}, {}
    for kd in KAND + ["Z0"]:
        for d in DS:
            r, ms_ = [], []
            for s in SEEDS:
                m, a = latih(kd, d, s, Btr, ytr, Bva, yva_ai)
                r.append(a)
                ms_.append(m)
            val[(kd, d)] = float(np.mean(r))
            model_simpan[(kd, d)] = ms_
            log(f"  {kd} d={d}: val AUROC {np.mean(r):.4f} (sd {np.std(r):.4f})")
    cand = max(((k, d) for k in KAND for d in DS), key=lambda x: val[x])
    log(f"\nKandidat terpilih (val saja): {cand[0]} d={cand[1]} (val {val[cand]:.4f})")
    z0 = ("Z0", cand[1])

    # ---- Tahap 2: test, satu kali
    paths = {"source": None}
    for c in CRFS:
        paths[f"crf{c:02d}"] = rf"D:\Skripsi\data\fitur\h1_crf{c:02d}.h5"
    data = {}
    for k, p in paths.items():
        if k == "source":
            data[k] = (Zs, Fs, ms)
        else:
            data[k] = baca_cls(p, split_df)
    irisan = set.intersection(*[set(v[2].file_name[v[2].split == "test"]) for v in data.values()])
    ref = ms[ms.split == "test"].set_index("file_name").loc[sorted(irisan)].reset_index()
    files = ref.file_name.tolist()
    log(f"Video test (irisan): {len(files)}")
    y_ai = (ref.label.values == 0).astype(int)
    src, grp = ref.source_model.values, ref.group.values

    # skor B0 (ensemble 5 seed dari eval_h1) pada kondisi yang sama
    md = Path(r"D:\Skripsi\data\hasil\b0_v2")
    mean, std = np.load(md / "mean.npy"), np.load(md / "std.npy")
    b0m = muat_model(md, SEEDS)
    S = {"B0": {}, "C": {}, "Z0": {}}
    for k, (Z, F, meta) in data.items():
        pos = meta.reset_index(drop=True).reset_index().set_index("file_name").loc[files, "index"].values
        Xb, Zb, Fb = F[pos], Z[pos], F[pos]
        S["B0"][k] = 1 - p_real(b0m, ((Xb - mean) / std).astype(np.float32)).mean(0)
        Bt = nm.apply(Zb, Fb)
        S["C"][k] = 1 - np.mean([prob(m, Bt) for m in model_simpan[cand]], axis=0)
        S["Z0"][k] = 1 - np.mean([prob(m, Bt) for m in model_simpan[z0]], axis=0)
    assert abs(auc(y_ai, S["B0"]["source"]) - 0.8376) < 2e-3, "B0 source tidak cocok dengan pilot"

    pairs = {"semua": np.ones(len(files), bool), "MSVD_vs_Sora": (src == "MSVD") | (src == "Sora"),
             "MSVD_vs_VEO3": (src == "MSVD") | (src == "VEO3")}
    log("\n== AUROC test (titik) ==")
    log(f"{'model':5s} " + " ".join(f"{k:>8s}" for k in data))
    for nama in ("B0", "C", "Z0"):
        log(f"{nama:5s} " + " ".join(f"{auc(y_ai, S[nama][k]):8.4f}" for k in data))
    log("per pasangan (source / crf40):")
    for nama in ("B0", "C", "Z0"):
        log(f"  {nama}: " + "; ".join(f"{pn} {auc(y_ai[sel], S[nama]['source'][sel]):.4f}/{auc(y_ai[sel], S[nama]['crf40'][sel]):.4f}"
                                      for pn, sel in pairs.items()))

    # subset jalan pintas
    meta = pd.DataFrame([json.loads(l) for l in open(r"D:\Skripsi\data\comgenvid\metadata.jsonl", encoding="utf-8")])
    ref2 = ref.merge(meta[["file_name", "width", "height", "fps_round"]].drop_duplicates("file_name"),
                     on="file_name", how="left")
    assert ref2.width.notna().all() and len(ref2) == len(ref)
    msvd = ref2.source_model == "MSVD"
    subsets = {"MSVD30fps_vs_Sora": (msvd & (ref2.fps_round == 30)) | (ref2.source_model == "Sora"),
               "MSVD24-25fps_vs_VEO3": (msvd & ref2.fps_round.isin([24, 25])) | (ref2.source_model == "VEO3"),
               "MSVD>=700p_vs_VEO3": (msvd & (np.minimum(ref2.width, ref2.height) >= 700)) | (ref2.source_model == "VEO3")}
    log("\n== Subset jalan pintas (AUROC source; n) ==")
    hasil_sub = {}
    for sn, sel in subsets.items():
        sel = sel.values
        hasil_sub[sn] = {n: auc(y_ai[sel], S[n]["source"][sel]) for n in ("B0", "C", "Z0")}
        log(f"  {sn} (n={sel.sum()}): " + ", ".join(f"{n} {v:.4f}" for n, v in hasil_sub[sn].items()))

    # bootstrap berpasangan
    rng = np.random.default_rng(args.rng)
    cl = {s: [np.where(src == s)[0][grp[src == s] == u] for u in pd.unique(grp[src == s])] for s in sorted(set(src))}
    nb = args.boot
    keys = ["C-B0 source", "C-B0 crf40", "Δ_C(40)", "Δ_B0(40)", "Δ_C(40)-Δ_B0(40)", "C-Z0 source"]
    bt = {k: np.zeros(nb) for k in keys}
    for b in range(nb):
        idx = np.concatenate([np.concatenate([cl[s][i] for i in rng.integers(0, len(cl[s]), len(cl[s]))]) for s in cl])
        yb = y_ai[idx]
        a = {(n, k): auc(yb, S[n][k][idx]) for n in ("B0", "C", "Z0") for k in ("source", "crf40")}
        bt["C-B0 source"][b] = a["C", "source"] - a["B0", "source"]
        bt["C-B0 crf40"][b] = a["C", "crf40"] - a["B0", "crf40"]
        bt["Δ_C(40)"][b] = a["C", "crf40"] - a["C", "source"]
        bt["Δ_B0(40)"][b] = a["B0", "crf40"] - a["B0", "source"]
        bt["Δ_C(40)-Δ_B0(40)"][b] = bt["Δ_C(40)"][b] - bt["Δ_B0(40)"][b]
        bt["C-Z0 source"][b] = a["C", "source"] - a["Z0", "source"]
    pt = {"C-B0 source": auc(y_ai, S["C"]["source"]) - auc(y_ai, S["B0"]["source"]),
          "C-B0 crf40": auc(y_ai, S["C"]["crf40"]) - auc(y_ai, S["B0"]["crf40"]),
          "Δ_C(40)": auc(y_ai, S["C"]["crf40"]) - auc(y_ai, S["C"]["source"]),
          "Δ_B0(40)": auc(y_ai, S["B0"]["crf40"]) - auc(y_ai, S["B0"]["source"]),
          "C-Z0 source": auc(y_ai, S["C"]["source"]) - auc(y_ai, S["Z0"]["source"])}
    pt["Δ_C(40)-Δ_B0(40)"] = pt["Δ_C(40)"] - pt["Δ_B0(40)"]
    log(f"\n== Selisih berpasangan ({nb} resampel; titik [CI95]) ==")
    ci = {}
    for k in keys:
        lo, hi = np.percentile(bt[k], [2.5, 97.5])
        ci[k] = (float(pt[k]), float(lo), float(hi))
        log(f"  {k}: {pt[k]:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    # keputusan docs/09 sec. 4
    k1 = ci["C-B0 source"][1] > 0
    k2 = (ci["C-B0 crf40"][1] > 0) and (pt["Δ_C(40)"] >= pt["Δ_B0(40)"] - 1e-12 or pt["Δ_C(40)"] >= -0.039)
    k3 = all(hasil_sub[s]["C"] >= hasil_sub[s]["B0"] and hasil_sub[s]["C"] >= 0.80 for s in hasil_sub)
    k4 = pt["C-Z0 source"] >= 0.01
    log(f"\n== Keputusan (docs/09 §4) ==\n  1 kualitas dasar: {k1}\n  2 ketahanan CRF40: {k2}\n  3 jalan pintas: {k3}\n  4 bukan sekadar tampilan: {k4}")
    if k1 and k2 and k3 and k4:
        v = "BERHASIL"
    elif k1 and (not k3 or not k4):
        v = "KLAIM DICABUT (kriteria 3/4 gagal)"
    elif k1:
        v = "MENINGKATKAN DASAR, ketahanan belum"
    else:
        v = "TIDAK BERHASIL di CLS saja"
    log(f"  => {v}")
    (out / "hasil_kandidat.txt").write_text("\n".join(L), encoding="utf-8")
    (out / "hasil_kandidat.json").write_text(json.dumps({"kandidat": list(cand), "val": {f"{k[0]}_{k[1]}": v_ for k, v_ in val.items()},
                                                         "ci": ci, "subset": hasil_sub, "keputusan": v}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
