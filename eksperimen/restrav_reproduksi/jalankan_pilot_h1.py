"""Penggerak pilot H1: re-encode (CPU) dan ekstraksi fitur (GPU) berjalan tumpang-tindih.

Urutan CRF: 0 (kontrol pipeline), 40, 20, 30, 10. Split test, dipakai=True saja.
Bisa dilanjutkan: reencode.py dan ekstrak_fitur.py melewati pekerjaan yang sudah selesai.
Log: D:\\Skripsi\\data\\reenc\\pilot_h1.log
"""
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
PY = sys.executable
ORDER = [0, 40, 20, 30, 10]
OUT = Path(r"D:\Skripsi\data\reenc")
FIT = Path(r"D:\Skripsi\data\fitur")
q = queue.Queue()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ekstraksi():
    while True:
        crf = q.get()
        if crf is None:
            return
        log(f"ekstraksi CRF {crf} mulai")
        r = subprocess.run([PY, str(HERE / "ekstrak_fitur.py"), "--data", str(OUT / f"crf{crf:02d}"),
                            "--out", str(FIT / f"h1_crf{crf:02d}.h5")], cwd=HERE)
        log(f"ekstraksi CRF {crf} selesai (exit {r.returncode})")


def main():
    t = threading.Thread(target=ekstraksi)
    t.start()
    for crf in ORDER:
        log(f"encode CRF {crf} mulai")
        r = subprocess.run([PY, str(HERE / "reencode.py"), "--crf", str(crf), "--split", "test",
                            "--out-root", str(OUT)], cwd=HERE)
        log(f"encode CRF {crf} selesai (exit {r.returncode})")
        if r.returncode == 0:
            q.put(crf)
    q.put(None)
    t.join()
    log("PILOT SELESAI")


if __name__ == "__main__":
    main()
