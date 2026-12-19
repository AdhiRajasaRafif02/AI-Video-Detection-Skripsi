# Hasil eksperimen ReStraV (lokal)

Setiap run dicatat di sini: tanggal, data, protokol, angka, dan batasannya. File output (fitur, model, prediksi) ada di `D:\Skripsi\data\` dan tidak di-commit.

---

## Run 1 — Reproduksi apa adanya pada ComGenVid asli (22 Nov 2026)

**Status: hasil nyata, tetapi protokolnya belum bersih. Belum boleh dipakai sebagai angka B0 final.**

### Data dan ekstraksi
- ComGenVid, video asli tanpa re-encode: 5.100 video (MSVD 1.700 real, Sora 1.700 fake, VEO3 1.700 fake).
- `ekstrak_fitur.py`: 5.100 berhasil, 0 gagal, 0 NaN, 1,20 s/video (total 1 jam 42 menit di GTX 1650).
- Output: `D:\Skripsi\data\fitur\comgenvid_asli.h5` (21 fitur + CLS per frame).

### Protokol (`train_lokal.py`, logika sama dengan `train.py` upstream)
- Balancing: 1.700 real + 1.700 fake diambil acak (seed 42) dari 3.400 fake, sehingga 1.700 video fake tidak dipakai.
- Split 50/50 stratified: train 1.700, test 1.700 (850 real, 424 Sora, 426 VEO3).
- MLP 21→64→32→1, 10 epoch, satu seed (42).
- Normalisasi mean/std dihitung dari seluruh data sebelum split (kebocoran kecil, mengikuti upstream).
- Threshold τ* = 0,480 dipilih dari F1 di train (F1 train = 0,805).

### Angka (test, n = 1.700)

| Metrik | Nilai |
|---|---|
| Accuracy | 0,758 |
| Precision (kelas real) | 0,741 |
| Recall (kelas real) | 0,793 |
| F1 | 0,766 |
| AUROC | 0,834 |

Confusion matrix (baris = label benar [fake, real], kolom = prediksi [fake, real]): `[[614, 236], [176, 674]]`.

Per sumber (dihitung dari `test_predictions_all.csv`):

| Sumber | n test | Accuracy pada τ* | Rata-rata P(real) | AUROC vs MSVD |
|---|---|---|---|---|
| MSVD (real) | 850 | 0,793 | 0,676 | — |
| Sora | 424 | 0,715 | 0,348 | 0,820 |
| VEO3 | 426 | 0,730 | 0,301 | 0,847 |

Log lengkap: `D:\Skripsi\data\hasil\comgenvid_asli_train.log`.

### Cara membaca hasil ini
- **Fakta:** pada data dan protokol ini, ReStraV mencapai AUROC 0,834. Ini satu run dengan satu seed, jadi belum ada ukuran variasi.
- **Belum dibandingkan** dengan angka di paper ReStraV. Datanya berbeda (paper memakai benchmark lain), jadi selisihnya belum bisa ditafsirkan.
- **Interpretasi asisten (belum diuji):** ComGenVid punya perbedaan sistematis antar kelas (bitrate, FPS, resolusi, watermark Sora). Kalau 21 fitur memanfaatkan jalan pintas itu, AUROC seharusnya mendekati 1. Angka 0,83 tidak mendukung dugaan jalan pintas yang kuat, tetapi juga tidak menyingkirkannya. Ini perlu diuji dengan re-encode seragam.
- Kebocoran normalisasi kemungkinan kecil pengaruhnya, tetapi tetap harus dihilangkan di protokol B0.

### Yang perlu dilakukan sebelum angka ini dipakai sebagai B0
1. Normalisasi di-fit pada train saja. → dikerjakan di Run 2
2. Split tetap (disimpan ke file), dipakai sama untuk semua CRF dan semua model. → Run 2
3. Beberapa seed (misalnya 5), laporkan rata-rata ± simpangan baku. → Run 2
4. Pertimbangkan memakai semua 3.400 video fake dengan class weight, bukan membuang separuhnya. → Run 2
5. Re-encode seragam (codec, FPS, resolusi yang sama untuk semua kelas) sebagai kontrol jalan pintas. → **belum**

---

## Run 2 — B0 protokol bersih pada ComGenVid asli (22 Nov 2026)

**Status: hasil nyata. Ini kandidat angka B0 untuk kondisi video asli.** Kontrol jalan pintas codec (re-encode seragam) belum dilakukan, dan protokolnya belum dikonfirmasi dosen.

### Protokol (`train_b0.py`, split dari `buat_split.py`)

| Aspek | Upstream `train.py` (Run 1) | B0 (Run 2) | Alasan |
|---|---|---|---|
| Fitur, MLP, loss, optimizer, epoch | 21 fitur, 21-64-32-1, BCEWithLogits, Adam 1e-3, batch 32, 10 epoch | **sama** | Supaya B0 tetap ReStraV |
| Split | acak 50/50, tanpa kelompok | **tetap 60/20/20 per sumber, dikelompokkan per YouTube ID (MSVD)**, disimpan di `split/comgenvid_split_v1.csv` | MSVD punya 1.306 video YouTube untuk 1.700 klip (satu video sampai 21 klip). Split sama dipakai untuk semua CRF |
| Normalisasi | mean/std dari seluruh data | **dari train saja** | Menghilangkan kebocoran |
| Ketidakseimbangan kelas | buang 1.700 fake secara acak | **semua data dipakai, bobot per sampel** (total bobot real = fake) | Tidak membuang data; prior tetap 50/50 |
| Threshold τ | maks F1 di train | **maks balanced accuracy di val** | Tidak memilih di data latih; F1 bergantung proporsi kelas |
| Seed | 1 (seed torch tidak di-set) | **5 seed (0–4)**, split tetap | Mengukur variasi |

Ukuran: train 3.060 (1.020 per sumber), val 1.020, test 1.020 (340 MSVD, 340 Sora, 340 VEO3).

### Uji kebenaran (`uji_b0.py`): semua lulus
- Tidak ada grup (YouTube ID) yang muncul di lebih dari satu split.
- Setelah normalisasi, mean train ≈ 0 dan std train ≈ 1, sedangkan mean test ≠ 0 (statistik test tidak dipakai).
- Total bobot kelas real = fake (1.530 vs 1.530).
- AUROC sklearn = AUROC yang dihitung manual dengan rumus Mann-Whitney (termasuk nilai seri).
- Seed sama menghasilkan AUROC sama (0,8381 vs 0,8381).
- Kalau label train diacak, AUROC test = 0,48 (≈ 0,5). Artinya tidak ada jalur bocor label di pipeline.
- Info: 12 video punya jarak antar-frame = 0 (frame kembar). 10 MSVD (5 di antaranya ber-FPS ≤ 10,45, sehingga 24 frame dalam 2 detik pasti ada yang berulang; 2 berdurasi < 2 detik) dan 2 Sora. Jumlahnya kecil, tetapi frame kembar menghasilkan sudut yang tidak terdefinisi dengan baik. Perlu dicatat sebagai batasan ReStraV pada video FPS rendah.

### Angka (test, n = 1.020, 5 seed, rata-rata ± simpangan baku)

| Metrik | B0 (split berkelompok) |
|---|---|
| **AUROC** | **0,834 ± 0,004** |
| AUROC MSVD vs Sora | 0,824 ± 0,005 |
| AUROC MSVD vs VEO3 | 0,845 ± 0,006 |
| Balanced accuracy (τ dari val) | 0,748 ± 0,010 |
| Accuracy | 0,763 ± 0,009 |
| F1 kelas real | 0,663 ± 0,013 |
| Real terdeteksi real (TPR) | 0,703 ± 0,063 |
| Sora terdeteksi fake | 0,782 ± 0,051 |
| VEO3 terdeteksi fake | 0,804 ± 0,038 |
| τ terpilih | 0,56 ± 0,07 |

AUROC per seed: 0,8366; 0,8281; 0,8344; 0,8377; 0,8352.

### Diagnostik: split acak tanpa kelompok (`split/comgenvid_split_acak_v1.csv`)
Protokol sama, hanya splitnya acak per klip. Di split ini 26,5% klip MSVD test punya klip "saudara" (YouTube ID sama) di train.

| | Split berkelompok | Split acak |
|---|---|---|
| AUROC | 0,834 ± 0,004 | 0,842 ± 0,002 |
| Balanced accuracy | 0,748 ± 0,010 | 0,770 ± 0,006 |

Selisihnya kecil (±0,007 AUROC). Isi test kedua split berbeda, jadi perbandingan ini kasar. **Interpretasi asisten:** kebocoran klip saudara MSVD hanya sedikit menaikkan angka. Split berkelompok tetap dipakai karena lebih jujur.

### Cara membaca
- **Fakta:** pada ComGenVid asli dengan protokol bersih, ReStraV mencapai AUROC 0,834 ± 0,004. Ini sangat dekat dengan Run 1 (0,834), jadi kebocoran normalisasi dan pembuangan data di upstream tidak mengubah AUROC secara berarti pada data ini.
- Variasi antar seed kecil untuk AUROC (±0,004), tetapi τ berubah cukup besar (0,45–0,61). Metrik yang memakai threshold (accuracy, TPR) lebih tidak stabil. **Usulan asisten:** AUROC dijadikan metrik utama.
- VEO3 sedikit lebih mudah dibedakan dari MSVD daripada Sora.
- Jalan pintas codec/resolusi/FPS **belum** dikontrol. Itu langkah berikutnya (re-encode seragam).

### Reproduksi
```powershell
cd eksperimen\restrav_reproduksi
..\..\.venv\Scripts\python.exe buat_split.py
..\..\.venv\Scripts\python.exe uji_b0.py D:\Skripsi\data\fitur\comgenvid_asli.h5
..\..\.venv\Scripts\python.exe train_b0.py --h5 D:\Skripsi\data\fitur\comgenvid_asli.h5 --out D:\Skripsi\data\hasil\b0_asli
```
Output (`metrik_per_seed.csv`, `ringkasan.csv`, `prediksi_test.csv`, model per seed) ada di `D:\Skripsi\data\hasil\b0_asli\`.

---

## Run 3 — B0 pada split v2 (18 Des 2026)

**Status: hasil nyata. Menggantikan Run 2 sebagai angka B0 yang dipakai.**

Split v2 = split v1 + kolom `dipakai`: 7 klip MSVD dikeluarkan (durasi < 2,0 s atau FPS < 11,5; aturan fisik, ditetapkan sebelum melihat hasil kompresi). 5.093 video: MSVD 1.693, Sora 1.700, VEO3 1.700. Split antar video tidak berubah dari v1 (diverifikasi).

| Metrik (test, 1.019 video, 5 seed) | Nilai |
|---|---|
| AUROC | **0,8351 ± 0,0027** |
| AUROC MSVD vs Sora | 0,8242 ± 0,0040 |
| AUROC MSVD vs VEO3 | 0,8460 ± 0,0062 |
| Balanced accuracy | 0,7531 ± 0,0046 |

`uji_b0.py` pada v2: semua lulus (determinisme 0,8382 = 0,8382; AUROC label diacak 0,5126; bobot kelas 1.528 = 1.528). Skor ensemble 5 seed pada test: AUROC 0,8376 (CI 95% bootstrap 2.000 resampel [0,811; 0,863]; rincian di bawah). Output: `D:\Skripsi\data\hasil\b0_v2\`.

## Run 4 — B0-CLS (varian; 18 Des 2026)

**Status: hasil nyata.** Geometri dan MLP identik; ruang embedding hanya token CLS (384-D) dari array `cls` yang tersimpan (`buat_fitur_cls.py`; CLS tersimpan float16, dihitung float32). Korelasi rata-rata 21 fitur dengan versi CLS+patch: 0,78.

| Metrik (test, 1.019 video, 5 seed) | B0 (CLS+patch) | B0-CLS |
|---|---|---|
| AUROC | 0,8351 ± 0,0027 | **0,7760 ± 0,0034** |
| AUROC MSVD vs Sora | 0,8242 | 0,7445 ± 0,0043 |
| AUROC MSVD vs VEO3 | 0,8460 | 0,8074 ± 0,0031 |
| Balanced accuracy | 0,7531 | 0,7022 ± 0,0052 |

Selisih AUROC ±0,06, jauh di atas simpangan baku seed. Konsekuensi: projector berbasis CLS tidak boleh dibandingkan langsung dengan B0; pembanding yang sebanding adalah B0-CLS. Output: `D:\Skripsi\data\hasil\b0cls_v2\`.

## Probe jalan pintas (18 Des 2026, hasil nyata, pada split v1 test)

- **Metadata saja** (GradientBoosting): FPS + durasi + jumlah frame → AUROC **1,000** (semua; MSVD vs Sora; MSVD vs VEO3); resolusi + aspek 0,956; bitrate + ukuran 0,935; semua metadata 1,000.
- **B0 pada subset terkontrol** (prediksi test rata-rata 5 seed, B0 Run 2, tanpa CI; subset kecil): MSVD 30 fps vs Sora 0,813 (n=549); MSVD 24–25 fps vs VEO3 0,867 (n=423); MSVD landscape vs Sora landscape 0,861 (n=407); MSVD landscape 30 fps vs Sora landscape 0,848 (n=276); MSVD ≥ 700p vs VEO3 0,821 (n=384, real hanya 44).
- **Frame kembar sisa** (jarak antar-frame terkecil ≈ 0): setelah aturan `dipakai`, 3 MSVD + 2 Sora, **semua di train, 0 di test**. Ketujuh klip yang dikeluarkan semuanya punya frame kembar.

## Uji pipeline re-encode (18 Des 2026, 12 video, CRF 0 dan 20)

- Tanpa `-copyts`: 3 dari 4 klip MSVD bergeser (median selisih fitur 3–7%) karena `start_time` ≠ 0. Dengan `-copyts`: 10/12 identik persis di CRF 0; 2 klip MSVD (59,94 fps VFR) bergeser satu dari 24 frame (selisih waktu ±0,7 ms; target jatuh di batas frame). Detail dan aturan rujukan: `docs/07` Perubahan 1–3.
- Waktu: encode ±1,9 s/video (3 worker × 3 thread), ekstraksi 0,77–1,69 s/video.

## Run 5+ — Pilot H1 (sedang berjalan, 18 Des 2026)

Aturan keputusan: `docs/07`. Hasil menyusul di sini setelah `eval_h1.py` dijalankan.

## Probe tambahan 18 Des 2026 (hasil nyata, split v2 test, source)

- **Arah curvature (berlawanan dengan premis paper):** `mu_t` real 100,05° vs AI 94,14°, gap real − AI +5,91° (CI 95% [+4,91; +6,92], 2.000 resampel). `var_t` real 47,8 vs AI 43,5. Median `mu_d` per sumber: MSVD 267,7; Sora 240,3; VEO3 173,1 (real lebih tinggi). Penjelasan = hipotesis belum diuji; lihat `docs/07` Perubahan 5.
- **AUROC fitur tunggal (positif = AI; AI bernilai lebih rendah):** `mx_t` 0,712; `mu_t` 0,706; `var_d` 0,701; `th1` 0,700; `mn_d` MSVD vs Sora 0,497 dan MSVD vs VEO3 0,573. Tidak ada jalan pintas satu fitur (bandingkan MLP 0,835).

**Source dengan 2.000 resampel bootstrap** (ensemble 5 seed, 1.019 video test, resampel per kelompok di dalam sumber; `eval_h1.py`, seed acak 12345): AUROC **0,8376 [0,8109; 0,8632]**; MSVD vs Sora 0,8268 [0,7937; 0,8596]; MSVD vs VEO3 0,8483 [0,8165; 0,8758]; gap `mu_t` real − AI +5,91° [+4,91; +6,92]. Setengah lebar CI ±0,026, jadi selisih di bawah ±0,03 AUROC antar kondisi sulit dibedakan dari derau pada n ini (dasar δ = 0,03 di `docs/07`).


## Run 5 — Pilot H1 (kompresi H.264 CRF 0/10/20/30/40, test split v2) — 18 Des 2026

Dijalankan **persis** menurut `docs/07` (aturan dikunci dan di-commit sebelum fitur CRF 40 ada: commit `705909e`, fitur `h1_crf40.h5` dibuat 13:32). B0 split v2 (5 seed, ensemble rata-rata skor) dievaluasi pada 1.019 video test yang sama di semua kondisi (terbuang 0; encode dan ekstraksi 1.019/1.019 berhasil di tiap CRF); τ dari val source; bootstrap berpasangan 2.000×, seed 12345, resampel per kelompok di dalam sumber. Keluaran: `D:\Skripsi\data\hasil\h1\` (hasil_h1.txt, titik.csv, delta.csv, bitrate.csv, hasil_h1.json).

| Kondisi | AUROC semua [CI95] | MSVD vs Sora | MSVD vs VEO3 | Δ vs source [CI95] |
|---|---|---|---|---|
| source | 0,8376 [0,8109; 0,8632] | 0,8268 | 0,8483 | — |
| CRF 0 | 0,8376 | 0,8268 | 0,8483 | 0,0000 [−0,0000; +0,0000] (kontrol pipeline lulus) |
| CRF 10 | 0,8394 | 0,8292 | 0,8496 | +0,0018 [−0,0008; +0,0046] |
| CRF 20 | 0,8371 | 0,8277 | 0,8466 | −0,0004 [−0,0051; +0,0046] |
| CRF 30 | 0,8327 | 0,8286 | 0,8368 | −0,0049 [−0,0147; +0,0053] |
| CRF 40 | 0,7985 [0,7690; 0,8276] | 0,7996 | 0,7975 | **−0,0390 [−0,0585; −0,0202]** |

**Keputusan menurut `docs/07` §6 (δ = 0,03): TIDAK KONKLUSIF.** Titik Δ(40) = −0,039 melewati δ, tetapi batas atas CI (−0,020) tidak di bawah −δ (jadi "didukung" tidak terpenuhi), dan CI tidak berada di dalam (−0,03; +0,03) (jadi "tidak didukung" juga tidak terpenuhi). Monotonik terpenuhi (0 kenaikan titik antar-CRF berurutan). Rujukan = source (CI Δ(0) di dalam ±0,01).

**Pola yang teramati (deskriptif, bukan keputusan):**
- AUROC praktis datar sampai CRF 30 (|Δ| ≤ 0,005, semua CI memuat 0); penurunan hanya muncul di CRF 40 (turun 0,034 dari CRF 30, CI selisih [−0,051; −0,018]).
- Penurunan lebih besar pada MSVD vs VEO3 (Δ = −0,051 [−0,074; −0,029]) daripada MSVD vs Sora (−0,027 [−0,049; −0,007]). Pemisahan per sumber ini **tidak** ada dalam aturan keputusan (eksploratif).
- Gap `mu_t` (real − AI): +5,91° (source) → +5,92 / +5,74 / +5,59 → **+4,45° [+3,53; +5,36] (CRF 40)**; menyempit dan tetap positif. Deskriptif saja; penjelasan = hipotesis.
- Bitrate keluaran (Mbps, rata-rata): CRF 0: MSVD 9,4 / Sora 20,7 / VEO3 37,1; CRF 10: 3,0 / 4,2 / 7,8; CRF 20: 1,0 / 1,5 / 3,0; CRF 30: 0,32 / 0,49 / 0,73; CRF 40: 0,11 / 0,17 / 0,24. Source (asli): 9,3 / 1,41 / 4,33. Jadi CRF 0 menggelembungkan bitrate Sora dan VEO3 jauh di atas sumbernya, dan di setiap CRF bitrate tiap kelas berbeda (kelas tidak terkompresi setara).
- Catatan: `bal_acc` memakai τ dari val source dan menurun (0,761 → 0,728); bukan metrik keputusan.

**Langkah berikutnya menurut `docs/07` §9 (tidak konklusif):** satu kali pengulangan pada split val + test gabungan (±2.037 video), aturan keputusan tidak berubah, keputusan akhir dari pengulangan; keduanya dilaporkan. **Belum dijalankan** (butuh encode + ekstraksi val ±1.018 video per CRF, ±4 jam).


## Run 6 — Uji kandidat pembaca lintasan CLS (docs/09) — 18 Des 2026

Dijalankan sekali menurut `docs/09` (aturan dikunci dan di-commit sebelum eksperimen: `2a1965e`; skrip `dae72f9`). Keluaran: `D:\Skripsi\data\hasil\kandidat\` dan `kandidat.log`. Seleksi kandidat dan ukuran hanya dari AUROC val; test disentuh sekali.

**Val AUROC (rata-rata 5 seed):** C1 0,955–0,958; C2 0,994–0,995; C3 0,807; C4 0,962–0,968; **Z0 (hanya z mentah) 0,994–0,995**. Terpilih (val saja): C2 d=64.

**Test (1.019 video; titik):**

| Model | source | CRF 0 | CRF 10 | CRF 20 | CRF 30 | CRF 40 |
|---|---|---|---|---|---|---|
| B0 | 0,8376 | 0,8376 | 0,8394 | 0,8371 | 0,8327 | 0,7985 |
| C2 | 0,9948 | 0,9948 | 0,9948 | 0,9946 | 0,9934 | 0,9876 |
| **Z0** | 0,9948 | 0,9948 | 0,9948 | 0,9946 | 0,9933 | 0,9868 |

Selisih berpasangan (2.000 resampel): C2 − B0 pada source +0,157 [+0,131; +0,184]; pada CRF 40 +0,189; Δ_C(40) = −0,007 [−0,011; −0,004]; **C2 − Z0 pada source −0,0000 [−0,0004; +0,0004]**. Subset FPS/resolusi dicocokkan: C2 = Z0 = 0,993–0,997 di ketiganya (B0 0,81–0,87).

**Keputusan menurut docs/09 §4: KLAIM DICABUT** (kriteria 4 gagal: C2 tidak lebih baik dari Z0). Kriteria 1–3 terpenuhi secara angka, tetapi tidak bermakna, karena model hanya perlu mengenali tampilan frame.

**Arti (fakta terukur):** pada ComGenVid, statistik tampilan CLS DINOv2 (mean dan std atas waktu, tanpa arah gerakan) memisahkan asli dari AI dengan AUROC ≈ 0,995 dan nyaris tidak terganggu kompresi sampai CRF 40. Kontrol FPS dan resolusi tidak membantu karena yang dipakai model adalah tampilan/isi, bukan FPS atau resolusi. **Penjelasan (hipotesis, belum diuji):** isi dan gaya visual berbeda antar kelas (MSVD = klip YouTube lama; VEO3 = video dari prompt pengguna; README ComGenVid tidak menyatakan isi dicocokkan antar kelas; itu yang diperiksa, bukan bukti isinya berbeda). Apakah itu "isi" atau "tampilan khas generator" tidak bisa dibedakan dari data ini. C3 (hanya besar gerakan antar frame) mendapat val 0,807, mirip B0; C1 dan C4 (selisih bertanda) 0,955–0,968 tetapi **belum dikontrol** terhadap kebocoran tampilan lewat arah selisih.

**Konsekuensi:** (1) tidak ada solusi yang boleh diklaim dari uji ini; (2) ComGenVid sendiri tidak bisa menjadi dasar klaim tentang forensik temporal tanpa kontrol tampilan; (3) AUROC B0 0,84 lebih rendah daripada baseline satu-frame sederhana, sehingga kelemahan yang perlu dijawab adalah desain evaluasi, bukan hanya detektor.

**Uji pasca-hoc (eksploratif, di luar docs/09, dijalankan setelah hasil Run 6, test sekali):** regresi logistik (C=0,05, bobot seimbang, normalisasi dari train, split v2) pada CLS satu frame saja: frame tengah **0,9907**, frame pertama **0,9902**; rata-rata 24 frame 0,9931 (tanpa CI). Jadi satu frame saja sudah memisahkan kelas ≈ 0,99 pada data ini. Kontrol yang masih belum ada dan akan butuh pra-registrasi + izin: acak urutan frame dalam video (B0-CLS, C1, C4 harus turun bila sinyalnya temporal).

## Run 7 — Probe tahap 1 DecepTIV (docs/10; 18–19 Des 2026)

Dataset DecepTIV (usulan, belum disetujui dosen), subset Real + HunyuanVideo + Open-Sora (latih/val/uji dalam-generator) + Veo3-T2V (uji lintas-generator). 4.066 video, fitur 0 gagal. Manifes `split/deceptiv_manifest_v1.csv` (commit `b8c6fcb`) dan aturan (docs/10, commit `39cee28`) dikunci sebelum fitur. Crop persegi → 224×224 (bukan squash kode asli).

| Metode | Dalam-gabungan | Lintas-Veo3 [CI95] |
|---|---|---|
| M0 metadata | 1,000 | 0,995 [0,987; 1,000] |
| M1 satu frame | 0,930 | 0,888 [0,867; 0,909] |
| M2 B0 | 0,838 | **0,687** [0,650; 0,721] |
| M3 B0 acak | 0,673 | 0,596 [0,560; 0,632] |
| M4 B0-CLS | 0,765 | 0,673 [0,636; 0,709] |
| M5 B0-CLS acak | 0,675 | 0,607 [0,570; 0,644] |

Vonis docs/10 §6: **G1 gagal** (0,687 < 0,70), **G2 terpenuhi** (M2−M3 = +0,091 [+0,051; +0,130]), **G3 gagal** (M2−M1 = −0,202 [−0,244; −0,160]), **G4 terpicu** (metadata 1,000). Keputusan: tidak mengunduh generator lain dan tidak menjalankan H1 di DecepTIV tanpa pra-registrasi baru dan keputusan mahasiswa/dosen. Audit kebocoran deskriptif bersih (lihat docs/10 §8). Rincian dan batasan: `docs/10` §8.

## Run 8 — Re-encode seragam DecepTIV, CRF 0 dan CRF 35 (docs/11; 19 Des 2026)
Hasil nyata. Aturan dikunci dan di-commit sebelum encode penuh (`3a6e58e`). Semua 4.066 video (asli dan AI, semua split) dipotong 2,5 s di tengah klip, crop persegi, 256×256, 24 fps, 60 frame, libx264 (CRF 0 dan CRF 35); 0 gagal; metadata seragam terverifikasi. Ekstraksi DINOv2 ±1 jam per kondisi. Tidak ada percobaan tambahan.

Lintas-Veo3 AUROC [CI95]; mentah (docs/10) → seragam CRF 0 → seragam CRF 35:
- metadata M0′: 0,995 → 0,656 → 0,636 (dalam-gabungan 1,000 → 0,557 → 0,535)
- satu frame M1′: 0,888 → 0,882 [0,860; 0,904] → 0,852 [0,827; 0,875]
- B0 M2′: 0,687 → 0,714 [0,679; 0,749] → 0,745 [0,712; 0,779]
- B0 acak M3′: 0,596 → 0,584 → 0,619
- fusi M6: 0,880 [0,857; 0,902] → 0,860 [0,835; 0,884]; fusi-acak M7: 0,880 → 0,853

Keputusan menurut docs/11 §4: Q1 netral (0,557 < 0,90); Q2 tampilan generator, bukan wadah (ΔM1 = −0,006 [−0,010; −0,002]); G1′ terpenuhi, G2′ terpenuhi, **G3′ gagal** di kedua kondisi (M2′ − M1′ = −0,168 dan −0,107, CI atas < 0); **Q4 fusi gagal** (M6 − M1′: gagal di CRF 0, terpenuhi tipis di CRF 35 dengan CI bawah +0,0001; M6 − M7 gagal di kedua kondisi; aturan butuh keduanya di kedua kondisi); Q5: B0 tahan (Δ lintas-Veo3 +0,031, dalam-gabungan −0,006; **dilatih dan diuji pada kondisi yang sama; transfer latih-bersih → uji-terkompresi belum diuji di DecepTIV**), satu frame dan fusi tidak tahan (Δ −0,02 sampai −0,04). Cabang: "G3′ gagal dan Q4 gagal" → bingkai ulang sebagai evaluasi terkontrol, bawa ke dosen. Rincian dan batasan: `docs/11` §8. Berkas tabel di `D:\Skripsi\data\hasil\deceptiv_seragam_crf00\`, `...crf35\`, dan dua CSV pembanding.

## Run 9 — Transfer latih CRF 0 → uji CRF 35, DecepTIV seragam (docs/12; 19 Des 2026)
Hasil nyata; aturan di-commit sebelum hasil (`0d6f034`); satu kali jalan. Tidak ada encode/ekstraksi baru. Δ transfer = AUROC(uji CRF 35) − AUROC(uji CRF 0), model dilatih pada CRF 0.
- dalam-gabungan: satu frame −0,047 [−0,058; −0,036]; **B0 −0,090 [−0,118; −0,061]**; fusi −0,049 [−0,060; −0,038]: semuanya "turun jelas" (CI atas < −0,03).
- lintas-Veo3: satu frame −0,041 [−0,055; −0,027]; B0 −0,033 [−0,068; +0,001]; fusi −0,034 [−0,048; −0,020]: tidak konklusif.
- R2 (G3″): M2 − M1 lintas-Veo3 uji CRF 35 = −0,161 [−0,201; −0,115] → tidak terpenuhi. R3 (G2″): M2 − M3 = +0,085 [+0,039; +0,133] → terpenuhi (Hunyuan hampir hilang +0,004; Open-Sora +0,121).
- Deskriptif: model dilatih pada CRF 35 (Run 8) memulihkan sebagian besar penurunan B0 (dalam-gabungan 0,746 → 0,829) tetapi tidak satu frame; hipotesis untuk B1, belum diuji terdaftar. Tidak bisa dibandingkan langsung dengan ComGenVid (CRF, resolusi 256 px, sumber, dataset berbeda). Koreksi: "B0 tahan CRF 35" (Run 8) hanya berlaku bila dilatih pada video terkompresi; pada transfer B0 turun lebih banyak daripada satu frame. Hipotesis B1 berstatus "kandidat" (muncul dari test yang sama). Rincian: `docs/12` §6.

## Run 10 — Konsistensi berpasangan asli-vs-H.264 untuk ReStraV, uji pada CRF 45 (docs/14; 19 Des 2026)
Hasil nyata; aturan di-commit sebelum encode CRF 45 dan hasil (`1459129`); satu kali jalan. Encode CRF 45 seragam (4.066/4.066 ok) + fitur baru; A0 bersih (CRF 0), A1 augmentasi-saja (CRF 0+35), A2 konsistensi (λ=0,1 dari val), kontrol satu frame M1c/M1a. Dalam-gabungan CRF 0/35/**45**: A0 0,835/0,746/**0,631**; A1 0,816/0,813/**0,747**; A2 0,815/0,813/**0,751**; satu frame bersih 0,929/0,882/**0,847**. Lintas-Veo3 CRF 45: A0 0,569; A1 0,629; A2 0,634; satu frame 0,790.
- D0 turun jelas (A0 −0,204 [−0,241; −0,163]); P2 terpenuhi (A2 − A0 +0,120 [+0,092; +0,148]); P1 formal terpenuhi tetapi **+0,0045 [+0,0027; +0,0062]** (kecil; λ terpilih di ujung terkecil grid); P3 tipis (−0,0206 [−0,0295; −0,0116]); **P4 tidak terpenuhi** (A2 − M1a −0,100 [−0,136; −0,065]).
- Bacaan jujur: perbaikan ≈ seluruhnya dari melatih dengan salinan terkompresi (A1), bukan dari suku konsistensi. ReStraV tetap jauh di bawah satu frame. Status kandidat; batasan di `docs/14` §8.

## Run 11 — Paket kontrol A pada fitur tersimpan (docs/18 §6; 19 Des 2026 malam; eksploratif)
Gerbang reproduksi docs/14 lulus (A0@45 0,6313; A1@45 0,7466; M1c@45 0,8474). K\* = K3a (satu frame, latih CRF 35 saja) dari val; aturan manfaat tidak terpenuhi (+0,0123 di CRF 45; −0,0179 di CRF 0). Rata-rata skor/embedding 24 frame: ≈ +0,013 di CRF 45; penurunan kompresi tetap ≈ −0,08. Kontrol paparan: A1s − A0 +0,113 ≈ A1 − A0 (+0,115); normalisasi menyumbang +0,012. Bootstrap blok (102 blok) melebarkan CI 10–25% tanpa mengubah kesimpulan. Transfer Open-Sora → Hunyuan: ReStraV 0,50–0,54 (≈ acak), satu frame 0,77–0,82. Rincian angka: `docs/18` §6; keluaran di `D:\Skripsi\data\hasil\deceptiv_paketA\`.

## Run 12 — Paket B: uji pada blok klip yang belum dipakai (docs/18 §7; 19 Des 2026 malam; terdaftar, satu kali jalan)
1.826 pasangan dari kolam train resmi DecepTIV (uji 294), model dilatih ulang, seleksi hanya val CRF 0+35, CRF 45 tak pernah dilihat. Dalam-gabungan CRF 45: **PB1 A1 − A0 = +0,1133 [rantai +0,0593; +0,1522] terkonfirmasi; PB2 A0 CRF45 − CRF0 = −0,2043 [−0,2533; −0,1576] terkonfirmasi; PB3 A1 − satu frame = −0,0994 [−0,1710; −0,0476] terkonfirmasi.** Konsistensi (A2 − A1) +0,0014 melintasi nol (efek +0,0045 lama tidak bereplikasi pasti). K3a (satu frame latih CRF 35) tidak memenuhi aturan manfaat (+0,0157 di CRF 45; −0,0117 di CRF 0). Satu frame juga turun (−0,0735). Unit bootstrap kecil (23 rantai, 19 blok). Bukan konfirmasi eksternal. Rincian: `docs/18` §7; keluaran di `D:\Skripsi\data\hasil\deceptiv_blokB\`.
