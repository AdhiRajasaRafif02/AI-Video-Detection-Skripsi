"""Re-encode seragam semua video manifes DecepTIV (aturan di docs/11, dikunci sebelum dijalankan).

Menyamakan: jendela waktu (2,5 s di tengah klip), FPS 24, crop persegi tengah lalu skala 256x256,
codec libx264 satu pengaturan (preset medium, GOP tetap 24, tanpa scene-cut), yuv420p, tag warna sama,
tanpa audio dan tanpa metadata. Satu nilai CRF per kondisi. Semua split (train/val/test) diproses.
Tidak menghapus jejak kompresi lama di piksel; hanya menyamakan wadah, FPS, resolusi, durasi.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

JENDELA, FPS, UKURAN = 2.5, 24, 256


def perintah(src, dst, start, crf):
    vf = f"crop='min(iw,ih)':'min(iw,ih)',scale={UKURAN}:{UKURAN}:flags=bicubic,fps={FPS},format=yuv420p"
    return ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{JENDELA}", "-i", str(src),
            "-an", "-map_metadata", "-1", "-vf", vf,
            "-frames:v", "60", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-g", "24", "-keyint_min", "24",
            "-sc_threshold", "0", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            str(dst)]


def satu(args):
    src, dst, start, crf = args
    if dst.exists() and dst.stat().st_size > 0:
        return ("lewati", str(dst), "")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.mp4")
    r = subprocess.run(perintah(src, tmp, start, crf), capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return ("gagal", str(dst), r.stderr[-200:])
    tmp.replace(dst)
    return ("ok", str(dst), "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--root-in", required=True)
    ap.add_argument("--root-out", required=True)
    ap.add_argument("--crf", type=int, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--maks", type=int, default=0)
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    meta = pd.read_csv(a.meta)[["path", "durasi"]]
    # metadata menyimpan path absolut/relatif? samakan ke path relatif manifes lewat generator/kategori/id
    meta2 = pd.read_csv(a.meta)
    meta2["rel"] = meta2.generator + "/" + meta2.kategori + "/videos/" + meta2.id.astype(str).str.zfill(4) + ".mp4"
    d = m.merge(meta2[["rel", "durasi"]], left_on="path", right_on="rel", how="left", validate="many_to_one")
    assert d.durasi.notna().all(), "durasi hilang"
    if a.maks:
        d = d.groupby("generator", group_keys=False).head(max(1, a.maks // 4))
    root_in, root_out = Path(a.root_in), Path(a.root_out)
    tugas = [(root_in / r.path, root_out / r.path, max(0.0, r.durasi / 2 - JENDELA / 2), a.crf) for r in d.itertuples()]
    ok = gagal = lewati = 0
    log = root_out / "gagal.txt"
    root_out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (st, dst, err) in enumerate(ex.map(satu, tugas), 1):
            if st == "ok":
                ok += 1
            elif st == "lewati":
                lewati += 1
            else:
                gagal += 1
                with open(log, "a", encoding="utf-8") as f:
                    f.write(f"{dst}\t{err}\n")
            if i % 200 == 0:
                print(f"{i}/{len(tugas)} ok={ok} lewati={lewati} gagal={gagal}", flush=True)
    print(f"SELESAI crf={a.crf}: ok={ok} lewati={lewati} gagal={gagal} dari {len(tugas)}", flush=True)
    sys.exit(1 if gagal else 0)


if __name__ == "__main__":
    main()
