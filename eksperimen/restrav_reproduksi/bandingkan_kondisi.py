"""Selisih berpasangan antar kondisi (docs/11 bagian 5): mis. M1 setelah re-encode dikurangi M1 mentah.
Bootstrap atas pair_id test, 2.000 resampel, seed 12345, resampel yang sama untuk kedua kondisi.
Pemakaian: bandingkan_kondisi.py --manifest M --a NAMA=skor_ai.csv --b NAMA=skor_ai.csv --metode M1_satu_frame M2_B0 ..."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TEST_SET = {"dalam_gabungan": ["HunyuanVideo", "Open-Sora"], "lintas_Veo3": ["Veo3-T2V"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--a", required=True, help="NAMA=path skor_ai.csv (dikurangi: A - B)")
    ap.add_argument("--b", required=True)
    ap.add_argument("--metode", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)[["path", "pair_id", "label"]]
    na, fa = a.a.split("=", 1)
    nb, fb = a.b.split("=", 1)
    A, B = pd.read_csv(fa), pd.read_csv(fb)
    d = A[["path", "split", "generator"]].merge(m, on="path", validate="one_to_one")
    assert (A.path.values == B.path.values).all(), "urutan baris beda"
    d["ai"] = 1 - d.label
    te = d[d.split == "test"]
    idx_by = {k: v.index.values for k, v in te.groupby("pair_id")}
    pids = np.array(list(idx_by))
    rng = np.random.RandomState(12345)
    rows = []
    boots = [rng.choice(pids, size=len(pids), replace=True) for _ in range(2000)]

    def auc(df, p, gens):
        ss = df[(df.generator == "Real") | df.generator.isin(gens)]
        return roc_auc_score(ss.ai.values, p[ss.index.values]) if ss.ai.nunique() > 1 else np.nan

    for met in a.metode:
        pa, pb = A[met].values, B[met].values
        for uji, gens in TEST_SET.items():
            pt = auc(te, pa, gens) - auc(te, pb, gens)
            ds = []
            for pick in boots:
                sub = d.loc[np.concatenate([idx_by[k] for k in pick])]
                ds.append(auc(sub, pa, gens) - auc(sub, pb, gens))
            rows.append({"metode": met, "uji": uji, f"{na}": auc(te, pa, gens), f"{nb}": auc(te, pb, gens),
                         "selisih": pt, "ci_bawah": np.nanpercentile(ds, 2.5), "ci_atas": np.nanpercentile(ds, 97.5)})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
