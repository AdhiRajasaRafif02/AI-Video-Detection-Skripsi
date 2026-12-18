"""Re-encode H.264 untuk eksperimen kompresi (pilot H1 dan seterusnya).

Hanya CRF yang diubah: resolusi dan FPS asli dipertahankan, tanpa audio.
Keluaran di <out-root>/crf<NN>/ dengan struktur path sama (kunci file_name sama) plus metadata.jsonl
terfilter, sehingga ekstrak_fitur.py --data <out-root>/crf<NN> dan train_b0.py --eval bisa dipakai apa adanya.
Setiap keluaran diverifikasi (ada, jumlah paket video sama dengan sumber). Bitrate dicatat di log CSV.

Contoh:
    python reencode.py --crf 20 40 --split test
"""
import argparse
import csv
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


def paket_video(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_packets",
                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split(",")[0])
    except Exception:
        return -1


def versi():
    v = subprocess.run([FFMPEG, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    return v


def encode(src, dst, crf, preset, threads):
    dst.parent.mkdir(parents=True, exist_ok=True)
    # -copyts: pertahankan timestamp asli. Sebagian klip MSVD punya start_time > 0; tanpa ini ffmpeg
    # menggesernya ke 0 dan sampler ReStraV (berbasis waktu) memilih jendela yang bergeser satu frame.
    cmd = [FFMPEG, "-nostdin", "-y", "-v", "error", "-copyts", "-i", str(src), "-map", "0:v:0", "-an",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",  # sisi genap (yuv420p); no-op bila sudah genap
           "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-fps_mode", "passthrough", "-threads", str(threads), str(dst)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stderr.strip()[-300:], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"D:\Skripsi\data\comgenvid")
    ap.add_argument("--split-csv", default=str(HERE / "split" / "comgenvid_split_v2.csv"))
    ap.add_argument("--split", default="test", help="test | val | train | all")
    ap.add_argument("--crf", type=int, nargs="+", required=True)
    ap.add_argument("--out-root", default=r"D:\Skripsi\data\reenc")
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="uji cepat: N video pertama per sumber")
    ap.add_argument("--include-excluded", action="store_true", help="ikutkan video dipakai=False")
    args = ap.parse_args()

    root = Path(args.data)
    meta = {}
    for line in open(root / "metadata.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            meta[r["file_name"]] = r
    sp = pd.read_csv(args.split_csv)
    if args.split != "all":
        sp = sp[sp.split == args.split]
    if not args.include_excluded:
        sp = sp[sp.dipakai.astype(bool)]
    if args.limit:
        sp = sp.groupby("source_model", group_keys=False).head(args.limit)
    files = sp.file_name.tolist()
    print(f"{versi()}\n{len(files)} video, CRF {args.crf}, preset {args.preset}, split {args.split}", flush=True)

    src_pk = {}
    for crf in args.crf:
        out = Path(args.out_root) / f"crf{crf:02d}"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
            for fn in files:
                m = {k: meta[fn][k] for k in ("file_name", "filename", "subset", "source_model", "width", "height", "fps", "duration_seconds")}
                f.write(json.dumps(m) + "\n")
        log_path = out / "log_encode.csv"
        selesai = set()
        if log_path.exists():
            selesai = {r["file_name"] for r in csv.DictReader(open(log_path, encoding="utf-8")) if r["status"] == "ok"}
        todo = [fn for fn in files if fn not in selesai]
        print(f"[CRF {crf}] {len(selesai)} sudah ok, {len(todo)} akan di-encode", flush=True)

        def kerja(fn):
            src, dst = root / fn, out / fn
            rc, err, dt = encode(src, dst, crf, args.preset, args.threads)
            if fn not in src_pk:
                src_pk[fn] = paket_video(src)
            n_out = paket_video(dst) if rc == 0 and dst.exists() else -1
            ok = rc == 0 and dst.exists() and n_out == src_pk[fn] and n_out > 0
            dur = float(meta[fn]["duration_seconds"])
            sb, ob = src.stat().st_size, (dst.stat().st_size if dst.exists() else 0)
            return {"file_name": fn, "source_model": meta[fn]["source_model"], "crf": crf,
                    "src_bytes": sb, "out_bytes": ob, "src_mbps": sb * 8 / dur / 1e6, "out_mbps": ob * 8 / dur / 1e6,
                    "paket_sumber": src_pk[fn], "paket_keluaran": n_out, "detik_encode": round(dt, 2),
                    "status": "ok" if ok else f"GAGAL rc={rc} {err}"}

        baru = not log_path.exists()
        t0 = time.time()
        with open(log_path, "a", newline="", encoding="utf-8") as lf:
            w = csv.DictWriter(lf, fieldnames=["file_name", "source_model", "crf", "src_bytes", "out_bytes", "src_mbps",
                                               "out_mbps", "paket_sumber", "paket_keluaran", "detik_encode", "status"])
            if baru:
                w.writeheader()
            with ThreadPoolExecutor(args.workers) as ex:
                for i, row in enumerate(ex.map(kerja, todo), 1):
                    w.writerow(row)
                    lf.flush()
                    if i % 50 == 0 or i == len(todo):
                        print(f"[CRF {crf}] {i}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
        df = pd.read_csv(log_path)
        gagal = df[df.status != "ok"]
        print(f"[CRF {crf}] selesai: {int((df.status == 'ok').sum())} ok, {len(gagal)} gagal", flush=True)
        if len(gagal):
            print(gagal[["file_name", "status"]].head(10).to_string(), flush=True)
        (out / "SELESAI.txt").write_text(f"{len(df) - len(gagal)} ok, {len(gagal)} gagal\n", encoding="utf-8")


if __name__ == "__main__":
    main()
