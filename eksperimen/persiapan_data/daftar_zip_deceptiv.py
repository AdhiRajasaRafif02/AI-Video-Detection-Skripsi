"""Baca daftar isi zip DecepTIV di Hugging Face TANPA mengunduh seluruh zip.

Cara kerja: zip menyimpan daftar file ("central directory") di bagian akhir.
Skrip ini meminta potongan byte (HTTP Range) saja, jadi hanya beberapa MB yang
terunduh per zip. Keluaran: CSV nama-file-dalam-zip + ukuran, untuk dicek
sebelum mengunduh dan mengekstrak.

Pemakaian (dari folder repo):
  .venv\\Scripts\\python.exe -I eksperimen\\persiapan_data\\daftar_zip_deceptiv.py Real HunyuanVideo

Catatan keamanan: zip berasal dari pihak luar, jadi hanya dibaca daftarnya,
tidak ada yang dieksekusi.
"""
import csv
import io
import sys
import urllib.request
import zipfile

REPO = "https://huggingface.co/datasets/sotossta/DecepTIV/resolve/main/{}.zip"
KELUAR = r"D:\Skripsi\data\deceptiv\log\isi_zip_{}.csv"


class BerkasHttp(io.RawIOBase):
    """Berkas read-only yang dibaca lewat HTTP Range (cukup untuk zipfile)."""

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as r:
            self.url = r.geturl()  # alamat akhir setelah redirect
            self.ukuran = int(r.headers["Content-Length"])
        self.pos = 0
        self._cache = (0, b"")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.ukuran + off
        return self.pos

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.ukuran:
            n = self.ukuran - self.pos
        if n <= 0:
            return b""
        awal, data = self._cache
        if awal <= self.pos and self.pos + n <= awal + len(data):
            hasil = data[self.pos - awal:self.pos - awal + n]
            self.pos += n
            return hasil
        ambil = max(n, 1 << 20)  # ambil minimal 1 MB per permintaan
        akhir = min(self.pos + ambil, self.ukuran) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{akhir}"})
        with urllib.request.urlopen(req) as r:
            blok = r.read()
        self._cache = (self.pos, blok)
        hasil = blok[:n]
        self.pos += len(hasil)
        return hasil

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def main(nama_list):
    for nama in nama_list:
        f = BerkasHttp(REPO.format(nama))
        with zipfile.ZipFile(f) as z:
            info = z.infolist()
        with open(KELUAR.format(nama), "w", newline="", encoding="utf-8") as h:
            w = csv.writer(h)
            w.writerow(["nama", "ukuran_asli", "ukuran_terkompres"])
            for i in info:
                w.writerow([i.filename, i.file_size, i.compress_size])
        total = sum(i.file_size for i in info)
        print(f"{nama}: zip {f.ukuran/1e9:.2f} GB, {len(info)} entri, isi {total/1e9:.2f} GB")


if __name__ == "__main__":
    main(sys.argv[1:])
