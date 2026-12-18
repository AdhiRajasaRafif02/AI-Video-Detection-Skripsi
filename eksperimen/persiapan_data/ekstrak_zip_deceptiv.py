"""Ekstrak zip DecepTIV secara aman: hanya `videos/*.mp4` dan `splits/*.txt`.

- Nama anggota zip diperiksa dengan pola ketat (zip dari luar dianggap tidak
  tepercaya, jadi jalur berbahaya ditolak). Hanya berkas yang dikenal yang ditulis.
- `videos_pert/` (versi video terganggu, ukurannya besar) dilewati.
- Keluaran dirapikan: <tujuan>/<Generator>/<Kategori>/videos/NNNN.mp4 dan .../splits/<s>.txt
- Bisa dilanjutkan: berkas yang sudah ada dengan ukuran sama dilewati.

Pemakaian (dari folder repo):
  .venv\Scripts\python.exe -I eksperimen\persiapan_data\ekstrak_zip_deceptiv.py ^
      D:\Skripsi\data\deceptiv\zip\Veo3-T2V\Veo3-T2V.zip Veo3-T2V D:\Skripsi\data\deceptiv\video
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

POLA = re.compile(r"^(?P<gen>[A-Za-z0-9._-]+)/(?P<kat>Firefighter|Soldier|Weather)/"
                  r"(?P<sub>videos/\d{4}\.mp4|splits/(?:train|val|test)\.txt)$")


def main(zip_path, generator, tujuan):
    tujuan = Path(tujuan).resolve()
    baru = lewat = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            m = POLA.match(info.filename)
            if not m or m["gen"] != generator:
                continue
            out = (tujuan / generator / m["kat"] / m["sub"]).resolve()
            if tujuan not in out.parents:
                raise RuntimeError(f"Jalur mencurigakan: {info.filename}")
            if out.exists() and out.stat().st_size == info.file_size:
                lewat += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            baru += 1
    print(f"{generator}: {baru} berkas baru, {lewat} sudah ada -> {tujuan / generator}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
