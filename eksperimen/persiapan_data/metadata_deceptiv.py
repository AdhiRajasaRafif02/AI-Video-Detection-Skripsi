"""Baca metadata teknis tiap video DecepTIV (FPS, resolusi, durasi, bitrate, codec).

Hanya membaca header video dengan PyAV, tidak mendecode frame (cepat).
Keluaran CSV: satu baris per video, dipakai untuk (1) aturan pengecualian,
(2) probe jalan pintas metadata.

Pemakaian (dari folder repo):
  .venv\Scripts\python.exe -I eksperimen\persiapan_data\metadata_deceptiv.py ^
      D:\Skripsi\data\deceptiv\video D:\Skripsi\data\deceptiv\metadata_video.csv
"""
import csv
import sys
from pathlib import Path

import av


def baca(path):
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 0.0
        dur = float(s.duration * s.time_base) if s.duration and s.time_base else (c.duration / av.time_base if c.duration else 0.0)
        return {
            "fps": round(fps, 4), "lebar": s.codec_context.width, "tinggi": s.codec_context.height,
            "durasi": round(dur, 4), "jml_frame": s.frames or 0,
            "bitrate": c.bit_rate or s.bit_rate or 0, "codec": s.codec_context.name,
            "pix_fmt": s.codec_context.pix_fmt, "ukuran_byte": Path(path).stat().st_size,
        }


def main(akar, keluar):
    akar = Path(akar)
    rows = []
    for p in sorted(akar.glob("*/*/videos/*.mp4")):
        gen, kat, _, nama = p.relative_to(akar).parts
        r = {"generator": gen, "kategori": kat, "id": p.stem, "path": str(p.relative_to(akar)).replace("\\", "/")}
        try:
            r.update(baca(p))
        except Exception as e:
            r["galat"] = repr(e)
        rows.append(r)
    kolom = ["generator", "kategori", "id", "path", "fps", "lebar", "tinggi", "durasi", "jml_frame",
             "bitrate", "codec", "pix_fmt", "ukuran_byte", "galat"]
    with open(keluar, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} video -> {keluar}; galat: {sum('galat' in r for r in rows)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
