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

## 7. Hasil (19 Des 2026; satu kali jalan, aturan §4 tidak diubah)

> **[Diperbarui malam 19 Des 2026, docs/18 §7]** Efek konsistensi +0,0045 pada split lama **tidak bereplikasi sebagai efek yang pasti** pada blok klip baru (A2 − A1 = +0,0014, CI melintasi nol). Bacaan aman: suku konsistensi tidak terbukti berguna; solusi yang terkonfirmasi = melatih dengan salinan terkompresi. Teks di bawah dipertahankan sebagai jejak.
Berkas mentah: `D:\Skripsi\data\hasil\deceptiv_konsistensi\` (`auroc.csv`, `selisih.csv`, `konfigurasi.json`, `log.txt`). Encode CRF 45: 4.066/4.066 berhasil; ekstraksi fitur: 4.066 berhasil, 0 gagal. λ terpilih dari val = **0,1** (AUROC val: 0,1 → 0,835; 1 → 0,828; 10 → 0,764), yaitu nilai terkecil di grid.

AUROC (test, titik estimasi; CI95 lengkap di `auroc.csv`):

| Metode | dalam-gabungan CRF 0 / 35 / **45** | lintas-Veo3 CRF 0 / 35 / **45** |
|---|---|---|
| A0 bersih | 0,835 / 0,746 / **0,631** | 0,714 / 0,681 / **0,569** |
| A1 augmentasi-saja | 0,816 / 0,813 / **0,747** | 0,712 / 0,721 / **0,629** |
| A2 konsistensi (λ=0,1) | 0,815 / 0,813 / **0,751** | 0,711 / 0,722 / **0,634** |
| M1c satu frame, latih bersih | 0,929 / 0,882 / **0,847** | 0,882 / 0,841 / **0,790** |
| M1a satu frame, latih CRF 0+35 | 0,916 / 0,887 / **0,851** | 0,840 / 0,803 / **0,767** |

Penerapan aturan (dalam-gabungan kecuali disebut; CRF 45 yang tidak pernah dipakai melatih):
- **D0 terpenuhi:** A0 turun **−0,204 [−0,241; −0,163]** dari CRF 0 ke CRF 45 (CI atas < −0,03). Satu frame (M1c) turun −0,082 [−0,099; −0,064]: ReStraV turun jauh lebih besar daripada satu frame di CRF 45.
- **P2 terpenuhi:** A1 − A0 = +0,115 [+0,088; +0,143]; A2 − A0 = +0,120 [+0,092; +0,148]; lintas-Veo3 A2 − A0 = +0,065 [+0,035; +0,095].
- **P1 terpenuhi secara formal, efek sangat kecil:** A2 − A1 = **+0,0045 [+0,0027; +0,0062]** (lintas-Veo3 +0,004 [+0,002; +0,007]); pada CRF 35 (terlihat saat melatih) −0,0001. Aturan P1 hanya mensyaratkan CI bawah > 0 dan **tidak punya ambang besaran** (kelemahan rancangan aturan; tidak diubah setelah hasil). Besarnya ≈ seperdelapan δ = 0,03, dan λ terpilih berada di ujung terkecil grid (λ=10 justru merugikan).
- **P3 terpenuhi tipis:** A2 − A0 pada CRF 0 = −0,0206 [−0,0295; −0,0116] (CI bawah −0,0295 > −0,03). Ada biaya sekitar 0,02 pada video bersih (Hunyuan −0,015; Open-Sora −0,026; Veo3 −0,003).
- **P4 tidak terpenuhi:** A2 − M1a = **−0,100 [−0,136; −0,065]**; lintas-Veo3 **−0,133 [−0,184; −0,085]**; A2 − M1c −0,096 [−0,133; −0,061]. ReStraV tidak melampaui satu frame.
- Dilaporkan tanpa keputusan: A2 turun −0,064 [−0,094; −0,034] dari CRF 0 ke CRF 45 (masih turun jelas, CI atas −0,034), jadi sisa kesenjangan terhadap A0 bersih (0,835) di CRF 45 adalah −0,084. Ruang perbaikan satu frame M1a − M1c di CRF 45: +0,004 [−0,004; +0,011] (dalam-gabungan), −0,023 [−0,036; −0,012] (lintas-Veo3: augmentasi tidak membantu satu frame di Veo3).

Cabang §5 (menurut aturan, formal): D0 ∧ P1 ∧ P2 ∧ P3 terpenuhi dan A2 − A0 > 0 pada lintas-Veo3 → **konsistensi berstatus solusi KANDIDAT**. **Bacaan jujur atas besarnya:** hampir seluruh perbaikan (+0,115 dari +0,120) berasal dari melatih dengan salinan terkompresi (A1 = B1-gaya), bukan dari suku konsistensi (+0,004). Yang didukung data: *melatih ReStraV dengan pasangan asli-vs-terkompresi memulihkan sekitar 0,12 AUROC di CRF 45*. Yang tidak didukung: bahwa konsistensi ala DCPT menambah berarti (jawaban atas catatan `[cek PDF]` di docs/13: pada ReStraV ini kontrol augmentasi-saja menjelaskan hampir semuanya). ReStraV tetap jauh di bawah satu frame (CRF 45: 0,751 vs 0,851).

## 8. Batasan hasil ini
- Data uji 418 pasangan sudah pernah dilihat (docs/10–12); latih hanya dua generator, satu generator uji lintas (Veo3); resolusi 256 px; CRF 45 pada 256 px adalah kompresi yang sangat berat dan tidak sebanding langsung dengan H1 ComGenVid. Status "kandidat"; konfirmasi butuh generator/dataset lain.
- CI bootstrap hanya mengacak pasangan uji; tidak mencakup variasi pelatihan (skor adalah rata-rata 5 seed, yaitu ansambel) dan perbandingan A1 vs A2 berpasangan, sehingga CI P1 sempit tidak berarti efeknya stabil antar seed (variasi antar seed tidak dinilai).
- λ hanya tiga nilai; satu kali jalan; tidak ada percobaan tambahan setelah melihat hasil.
- "Solusi" di sini berarti pemulihan sebagian pada satu pengaturan sintetis, bukan klaim ketahanan umum.
