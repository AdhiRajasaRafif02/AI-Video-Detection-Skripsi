# Kesiapan seminar proposal: telaah kritis dan daftar pekerjaan

**Dibuat:** 18 Desember 2026 (sesi Claude Code, Sonnet 5.5 high + advisor). **Status: DRAF, menunggu jawaban mahasiswa** pada bagian "Pertanyaan terbuka". Semua butir di bawah adalah **telaah dan usulan asisten**, bukan keputusan mahasiswa, bukan arahan dosen, dan bukan hasil eksperimen (kecuali yang ditandai "hasil nyata" dengan rujukan ke `eksperimen/restrav_reproduksi/HASIL.md`).

**Untuk chat penulisan Bab 1–3:** baca `CLAUDE.md`, `docs/00_KONTEKS_DAN_PROGRES.md`, `docs/05_studi_literatur_bab1_2026-11-21.md`, `eksperimen/restrav_reproduksi/HASIL.md`, dan file ini. Jangan menulis Bab 3 di sekitar P3 sebagai metode final sebelum butir 3 (persetujuan dosen) terjawab.

> **Pembaruan 18 Des 2026 (sore):** jawaban atas B1–B10 dan 6 pertanyaan ada di `docs/08`; aturan keputusan pilot H1 di `docs/07`. Isi bagian B di bawah dibiarkan apa adanya sebagai catatan telaah awal.

## A. Keadaan sebenarnya per 18 Des 2026

| Hal | Status |
|---|---|
| Hasil nyata | B0 pada ComGenVid video asli: AUROC 0,834 ± 0,004 (5 seed, test 1.020 video). Belum ada satu pun hasil di bawah kompresi. |
| Persetujuan dosen | Belum ada untuk projector (P3/P4), H1–H3, grid CRF, dataset, judul. Mahasiswa menyatakan belum ada perkembangan sejak 22 Nov. |
| Studi literatur | Draf Bab 1 ada (`docs/05`), banyak butir `[cek PDF]`. Cakiroglu dkk. dan MTOR belum dibaca di PDF. |
| Tanggal seminar, panduan prodi | Belum diketahui asisten. |

## B. Lubang desain yang akan ditemukan penguji (diurutkan dari paling berbahaya)

### B1. H1 belum terbukti: seluruh motivasi skripsi bertumpu pada hal yang belum diukur
Projector dan semua model B1–P4 hanya bermakna kalau B0 memang turun di bawah kompresi. Saat ini tidak ada data sama sekali tentang itu. Mekanisme noise→curvature 120° (docs/00 §8A.1) berasal dari **simulasi mainan**, dan docs/00 sendiri mencatat noise kompresi nyata berkorelasi antar-frame sehingga efek nyata bisa lebih kecil. Kalau B0 ternyata stabil sampai CRF 30, masalah penelitian hilang dan skripsi harus berpindah ke "analisis ketahanan" saja.
**Usulan:** pilot H1 dijadikan gerbang keputusan sebelum Bab 3 ditulis. Model B0 per seed sudah tersimpan di `D:\Skripsi\data\hasil\b0_asli\`; yang dibutuhkan adalah ekstraksi fitur untuk versi H.264 dari video **test** saja (1.020 video × CRF 0/20/40, perkiraan ±20 menit per kondisi pada GPU yang sama). *(Perkiraan waktu dari 1,2 s/video pada Run 1; belum diukur untuk video re-encode.)*

### B2. Baseline tidak sebanding dengan metode yang diusulkan (token mismatch)
B0 yang dijalankan memakai CLS + patch (98.688-D, sesuai kode resmi). Projector dirancang pada **CLS saja** (384-D, docs/00 §8A.2 dan §8B). Kalau P3 (CLS) dibandingkan dengan B0 (CLS+patch), selisih mencampur efek projector dan efek pilihan token. Baseline jujur adalah **B0-CLS**.
**Usulan:** jalankan ReStraV dengan CLS saja dari array `cls` yang sudah tersimpan di `comgenvid_asli.h5` (hitungan menit, tanpa DINOv2 lagi). Kalau AUROC B0-CLS jauh di bawah 0,834, desain projector berbasis CLS perlu dipikir ulang. Ini juga menjawab pertanyaan dosen soal "ringan".

### B3. "Source" bukan titik acuan yang setara untuk kedua kelas
Video "source" ComGenVid sudah terkompresi dan **berbeda per kelas** (perkiraan bitrate MSVD ±9 Mbps vs Sora ±1,4 Mbps; resolusi MSVD 320×240 dan sejenisnya vs Sora 480×720 vs VEO3 1280×720; FPS MSVD bervariasi, Sora 30, VEO3 24). Re-encode ke CRF tertentu merusak kelas secara tidak seragam, sehingga klaim "kedua kelas dikompresi setara" (docs/00 §3) belum terpenuhi di titik acuan. Pipeline ReStraV juga me-resize semua frame ke 224×224 (rasio aspek dipaksa, MSVD 4:3 di-upscale, VEO3 di-downscale), yang bisa menjadi jalan pintas sendiri.
**Usulan untuk Bab 3:** (a) kondisi kanonik: semua video di-re-encode dengan FPS, resolusi, dan codec yang sama sebelum CRF diterapkan; (b) probe real-vs-real dan fake-vs-fake sebagai lantai pembanding (saran Cakiroglu dkk., belum diverifikasi di PDF); (c) analisis per sumber (MSVD, Sora, VEO3) bukan hanya real vs gabungan.

### B4. Batas atas yang hilang: latih ulang pada CRF yang sama
H1 mengukur B0 dilatih di source dan diuji di CRF X. Itu mencampur **pergeseran distribusi** dengan **hilangnya informasi**. Kalau model yang dilatih langsung pada CRF X pulih ke AUROC tinggi, maka B1 (augmentasi) sudah cukup dan motivasi projector melemah. Penguji pasti menanyakan ini.
**Usulan:** tambahkan model batas atas "dilatih dan diuji pada CRF yang sama" (matched-CRF) di rancangan.

### B5. Ukuran efek vs ketidakpastian
Simulasi docs/02 menunjukkan keunggulan P3 atas P2/B1 hanya ±0,02–0,03 AUROC (sintetis, bukan hasil skripsi). Simpangan baku ±0,004 dari 5 seed hanya mengukur variasi inisialisasi dan urutan batch, **bukan** variasi pengambilan video test. Perbedaan sekecil itu perlu interval kepercayaan yang benar.
**Usulan:** paired bootstrap atas video test (berpasangan per video), dan aturan keputusan ditetapkan sebelum eksperimen (misalnya "P3 dianggap lebih baik bila CI 95% ΔAUROC terhadap B1 tidak mencakup 0").

### B6. Angka B0 (0,834) vs paper ReStraV (AUROC 98,63%)
Paper ReStraV (Tabel 1, MLP, uji 50k/50k dari VidProM): akurasi 94,17%, AUROC 98,63%. *(Dibaca dari teks ekstraksi alphaXiv; nomor halaman belum dicek di PDF NeurIPS. Abstrak pada teks yang sama menulis akurasi 97,17%, tidak cocok dengan Tabel 1 yang 94,17%: perlu dicek di PDF mana yang benar.)* Data dan generator berbeda (paper memakai data latih besar VSC + VidProM; di sini 3.060 video latih, real = MSVD resolusi rendah, fake = Sora dan VEO3), jadi **tidak bisa dibandingkan langsung**. Tetapi penguji akan bertanya kenapa jauh lebih rendah. Penjelasan yang mungkin (**semuanya belum diuji**): data latih kecil, perbedaan resolusi/rasio aspek, pipeline sampling berbeda, domain real MSVD. Perlu satu paragraf yang jujur tanpa menyalahkan dataset sebelum dianalisis.

### B7. Kedekatan dengan karya terdahulu
Cakiroglu dkk. (arXiv 2606.31004: re-encode dan frame berulang menurunkan ReStraV) dan MTOR (ReStraV di bawah gangguan, termasuk H.264 QP) sangat dekat dengan topik ini. Angka dari Cakiroglu (0,85→0,60) berasal dari cuplikan pencarian, **belum diverifikasi**. Paragraf kebaruan di Bab 1 tidak boleh ditulis sebelum kedua PDF dibaca. Klaim harus dibatasi: tidak ada klaim "pertama menguji ReStraV pada kompresi".

### B8. Cakupan klaim
Hanya dua generator (Sora, VEO3), satu sumber real (MSVD, klip pendek berkualitas rendah), satu codec (H.264/libx264). Klaim ke "deteksi video AI" secara umum, platform nyata (WhatsApp/TikTok), atau generator lain tidak didukung. Tulis sebagai batasan, bukan kelemahan tersembunyi.

### B9. Beban rancangan terlalu besar untuk S1
Rancangan sekarang: B0, B1, P1, P2, P3, P4 + ablasi distance/curvature + CRF unseen + multi-seed + bootstrap + (usulan di atas) B0-CLS, matched-CRF, probe real-vs-real. Biaya komputasi nyata: ±1,7 jam ekstraksi per kondisi untuk 5.100 video di GTX 1650, jadi 5 kondisi CRF ≈ 8,5 jam ekstraksi, belum termasuk re-encode. Perlu keputusan apa yang **inti** dan apa yang **opsional**, supaya proposal tidak menjanjikan lebih dari yang bisa dikerjakan.

### B10. Konvensi label
Kode memakai 1 = real, 0 = fake (skor = P(real)). Di docs/00 §9.4 "false positive pada real" ambigu. Tetapkan kelas positif secara eksplisit di Bab 3 (usulan: AI-generated = positif, lalu ubah skor = 1 − P(real) saat pelaporan), atau tulis jelas bahwa positif = real.

## C. Inkonsistensi di dokumen yang akan terbawa ke bab (perlu dirapikan)

1. `docs/00` §9.2 menyebut split 70/15/15, sedangkan split yang dipakai 60/20/20 (`split/comgenvid_split_v1.csv`).
2. `docs/00` §8A.3 memuat P1 (multi-skala + statistik robust) dan menamai usulan utama P3; §8B dan CLAUDE.md menyusun B0, B1, P2, P3, P4 tanpa P1. Putuskan apakah P1 dipertahankan.
3. Rumusan masalah 3 (distance-only/curvature-only/gabungan) tidak punya hipotesis yang sepadan (H1–H3 tidak mencakupnya).
4. Rancangan CRF lama (18/23/28/33/38) dan baru (0/10/20/30/40) pernah muncul; belum ada keputusan final.
5. `docs/00` §8A.2 menyebut CLS 384-D sementara baseline paper dan kode adalah CLS+patch; B2 di atas menyangkut hal yang sama.

## D. Daftar komponen yang harus siap untuk seminar proposal (usulan, perlu disesuaikan panduan prodi)

| Komponen | Status | Catatan |
|---|---|---|
| Judul (disetujui) | belum | dua kandidat di docs/00 §7 |
| Bab 1: latar belakang, rumusan masalah, tujuan, batasan, manfaat | belum ditulis | RM dan batasan perlu disesuaikan hasil bimbingan |
| Bab 1/2: studi literatur dengan sitasi terverifikasi | draf di docs/05 | banyak `[cek PDF]`; Cakiroglu dan MTOR belum dibaca |
| Bab 2: landasan teori (DINOv2, ReStraV, geometri lintasan, H.264/CRF, metrik) | bahan ada di docs/03 | perlu ditulis ulang dengan sitasi berlokasi |
| Bab 3: dataset, protokol, split, kondisi CRF, model, metrik, aturan keputusan, ancaman validitas | bahan di docs/00 §9 dan HASIL.md | tunggu keputusan B1–B5 dan persetujuan dosen |
| Hasil pendahuluan (bila disyaratkan prodi) | B0 video asli ada | pilot H1 + B0-CLS dianjurkan |
| Jadwal pengerjaan | belum | bergantung tanggal seminar dan batas kelulusan |
| Slide dan latihan tanya-jawab | belum | pertanyaan penguji: B1–B10 di atas |

## E. Pertanyaan terbuka untuk mahasiswa (isi jawaban di kolom kanan)

| # | Pertanyaan | Jawaban mahasiswa |
|---|---|---|
| 1 | Tanggal seminar proposal dan batas waktu kelulusan yang ditargetkan? | Belum diberi tahu; kemungkinan akhir Des / awal Jan, jadi secepat mungkin (18 Des). |
| 2 | File panduan/template prodi untuk Bab 1–3 proposal (struktur, gaya sitasi, apakah wajib hasil pendahuluan)? | Ada: zip `Seminar_proposal_rafif` (pedoman UI 2025, template TA, contoh proposal Teknik Komputer FTUI). Ringkasan di `docs/08` §10–11. Gaya sitasi final belum dikonfirmasi (contoh memakai numerik [n]). |
| 3 | Kapan bimbingan berikutnya? Bisakah dipakai untuk mengunci metode (projector, H1–H3, grid CRF, dataset) sebelum Bab 3 ditulis? | Rencananya hari ini, paling lambat minggu depan (18 Des). Bahan: `docs/08` §11. |
| 4 | Penguji seminar: pembimbing saja atau panel? Siapa dan bidangnya? | Menurut mahasiswa hanya Dr. Eng. Mia Rizkinia, S.T., M.T. Belum dikonfirmasi: apakah beliau juga pembimbing, dan bidang minatnya. |
| 5 | Dataset: ComGenVid satu-satunya? Kebijakan 29 video Sora ber-watermark dan klip MSVD bermasalah (5 FPS ≤ ±10,5 dan 2 berdurasi < 2 detik)? | ComGenVid; mahasiswa terbuka menambah. Watermark Sora boleh dipakai (asal klaim 29 video belum tertelusur). Klip MSVD bermasalah: 7 klip, dikeluarkan dengan aturan fisik (`docs/07` §2, `docs/08` §9). |
| 6 | Sumber daya komputasi: hanya GTX 1650 4 GB, atau ada akses GPU/server lain? | Hanya GTX 1650 4 GB; bersedia sewa GPU moderat. Terukur: cukup, sewa tidak disarankan (`docs/08` §9). |
