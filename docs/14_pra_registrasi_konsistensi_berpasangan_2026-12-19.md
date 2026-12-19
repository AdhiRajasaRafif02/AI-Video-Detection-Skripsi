# Pra-registrasi: konsistensi berpasangan asli-vs-H.264 untuk ReStraV (19 Des 2026; ditulis dan di-commit SEBELUM encode CRF 45, fitur CRF 45, dan hasil)

Status: **usulan asisten; mahasiswa menyetujui dijalankan (pesan 19 Des: "Sekarang lanjut"); belum dibahas dengan dosen.** Semua ambang dan λ adalah pilihan saya, kecuali δ = 0,03 (sama dengan docs/07, docs/11, docs/12). Dasar rujukan dan peringatan: `docs/13` (DCPT arXiv 2604.10102 §III-B; peringatan `[cek PDF]` bahwa gain DCPT bisa bercampur dengan efek augmentasi).

## 1. Pertanyaan
`docs/12` mengukur masalah: ReStraV yang dilatih pada video bersih turun jelas di CRF 35 (dalam-gabungan −0,090 [−0,118; −0,061]). Pertanyaan di sini: **apakah melatih ReStraV dengan pasangan (asli, versi H.264) dan suku konsistensi prediksi memulihkan penurunan itu pada tingkat kompresi yang tidak dipakai melatih (CRF 45), melebihi sekadar melatih dengan kedua versi tanpa suku konsistensi?**

## 2. Data dan prosedur
- Data: DecepTIV seragam (docs/11): fitur CRF 0 dan CRF 35 sudah ada; **CRF 45 baru dibuat** dengan `reenkode_seragam.py --crf 45` (prosedur identik docs/11 §2) dan `ekstrak_deceptiv.py`. Manifes dan split tidak berubah (`split/deceptiv_manifest_v1.csv`).
- Semua model memakai 21 fitur ReStraV (CLS+patch) dan MLP 21-64-32-1 protokol `train_b0.py` (bobot kelas, 10 epoch, Adam 1e-3, batch 32 pasangan, 5 seed 0–4, skor = rata-rata skor seed).
- Normalisasi di-fit hanya dari data latih metode itu (A0: CRF 0 train; A1 dan A2: gabungan CRF 0 dan CRF 35 train).
- CRF 45 **tidak pernah** dipakai melatih, memilih λ, atau memilih apa pun.

## 3. Metode (satu jalur kode; hanya suku yang dibedakan)
- **A0 bersih:** CE pada versi CRF 0 saja (setara B0 docs/12).
- **A1 augmentasi-saja (kontrol wajib):** CE pada versi CRF 0 dan versi CRF 35 dari video latih yang sama; tanpa suku konsistensi (λ = 0).
- **A2 konsistensi:** seperti A1 ditambah λ · KL simetris antara prediksi versi bersih dan versi CRF 35, dengan stop-gradient pada sisi bersih (rumus DCPT Pers. 5, bentuk Bernoulli). Hanya konsistensi prediksi (varian terkuat pada ablasi DCPT Tabel II); konsistensi fitur tidak dipakai.
- λ dipilih dari {0,1; 1; 10} dengan rata-rata AUROC val (dalam-gabungan, rata-rata CRF 0 dan CRF 35, rata-rata 5 seed); seri → λ lebih kecil. Pemilihan memakai val saja.
- **Kontrol satu frame:** M1c (regresi logistik pada CLS frame tengah, dilatih CRF 0) dan M1a (dilatih CRF 0 + CRF 35); C dari {0,001; 0,01; 0,1; 1} dengan AUROC val (M1c: CRF 0; M1a: rata-rata CRF 0 dan CRF 35).
- Uji: split test pada CRF 0, CRF 35 (terlihat saat latih untuk A1/A2), dan **CRF 45 (utama, tidak pernah terlihat)**; set dalam-gabungan dan lintas-Veo3, dua-duanya dilaporkan. Bootstrap berpasangan atas pair_id, 2.000 resampel, seed 12345, resampel sama untuk semua perbandingan.

## 4. Aturan membaca hasil (ditetapkan sekarang)
Semua pada CRF 45 kecuali dinyatakan lain; "terpenuhi" bila CI bawah > 0 (atau ambang yang disebut).
- **D0 (apakah ada penurunan yang diperbaiki):** Δ(A0) = AUROC(A0, CRF 45) − AUROC(A0, CRF 0) pada dalam-gabungan. "Turun jelas" bila CI atas < −0,03. Jika bukan turun jelas, P1–P2 dibaca "tidak ada penurunan yang cukup besar untuk diperbaiki" dan tidak dipakai sebagai bukti solusi.
- **P1 (konsistensi menambah di atas augmentasi):** A2 − A1, CI bawah > 0.
- **P2 (pelatihan sadar-kompresi memulihkan):** A1 − A0 dan A2 − A0, CI bawah > 0.
- **P3 (tidak merugikan bersih):** A2 − A0 pada CRF 0, CI bawah > −0,03.
- **P4 (terhadap satu frame):** A2 − M1a, dan A2 − M1c; dilaporkan; "ReStraV melampaui satu frame" hanya bila CI bawah > 0.
- Dilaporkan tanpa keputusan: semua Δ(CRF 45 − CRF 0) per metode; hasil pada CRF 35; ruang perbaikan satu frame (M1a − M1c).

## 5. Peta keputusan
- D0 turun jelas ∧ P1 ∧ P2 ∧ P3 pada dalam-gabungan, dan titik estimasi A2 − A0 > 0 pada lintas-Veo3 → **konsistensi menjadi solusi KANDIDAT** (bukan klaim; konfirmasi butuh generator lain atau CoCoVideo, data uji ini sudah pernah dilihat).
- P2 terpenuhi tetapi P1 tidak → perbaikan berasal dari **augmentasi/pelatihan pada video terkompresi (B1)**; konsistensi tidak terbukti; B1 menjadi solusi sederhana yang dilaporkan.
- P2 tidak terpenuhi → tidak ada perbaikan terbukti pada CRF 45; skripsi dibingkai evaluasi terkontrol (docs/11 cabang terakhir).
- P3 gagal → ada biaya pada video bersih; dilaporkan terlepas dari yang lain.
- Dalam semua cabang A2 tidak diklaim melampaui satu frame kecuali P4 terpenuhi. Tidak ada percobaan tambahan; langkah lanjutan butuh pra-registrasi baru.

## 6. Batasan sebelum hasil
Data uji 418 pasangan sudah pernah dilihat (docs/10–12); latih hanya dua generator; satu uji lintas generator (Veo3); resolusi 256 px; CRF 45 dibuat dengan prosedur yang sama (sumber lama jejak kompresi tetap ada, docs/11 §5); tiga nilai λ saja; hasil berstatus kandidat.
