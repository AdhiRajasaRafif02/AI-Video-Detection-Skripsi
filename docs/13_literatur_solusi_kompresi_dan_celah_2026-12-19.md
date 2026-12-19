# Literatur solusi ketahanan kompresi untuk detektor video AI, dan celah yang tersisa (19 Des 2026)

Status: **hasil pencarian dan bacaan nyata (teks dibaca lewat alphaXiv); arah di §4 adalah usulan asisten, belum disetujui mahasiswa/dosen.** Pencarian terbatas pada indeks arXiv/alphaXiv (±8 kueri, 19 Des 2026). Ini **bukan** pencarian literatur menyeluruh: Google Scholar, IEEE Xplore, ACM DL, dan prosiding CVPR/ICCV/NeurIPS belum diperiksa. Karena itu **"belum pernah dilakukan" tidak boleh ditulis sebagai klaim** (aturan CLAUDE.md butir 10); yang boleh ditulis hanya "dalam pencarian kami belum ditemukan".

## 1. Karya yang paling dekat (dibaca dari teks)
| Karya | Yang dilakukan | Lokasi bukti | Kedekatan dengan skripsi |
|---|---|---|---|
| **DCPT**, arXiv 2604.10102v2, "Degradation-Consistent Paired Training for Robust AI-Generated Image Detection" | DINOv2 ViT-B/14 **dibekukan** + kepala MLP 2 lapis (197 ribu parameter); latih dengan CE pada tampilan bersih dan terdegradasi + loss konsistensi fitur (jarak kosinus, bobot 0,5) + loss konsistensi prediksi (KL simetris, stop-gradient, bobot 0,1). Hasil pada **gambar** (Synthbuster): akurasi JPEG QF30 dari 52,3 (baseline) ke 69,5; rata-rata terdegradasi +9,1 poin | Abstrak; §III-B Pers. 3–5 (hlm. 2–3); Tabel I (hlm. 3) | **Sangat dekat dengan usulan projector P3 (loss konsistensi berpasangan).** Beda: gambar, JPEG/blur/resize, metrik akurasi, bukan video H.264 |
| **VINA**, arXiv 2605.21977v1, "Video as Natural Augmentation" | Melatih bersama gambar dan frame video (DINOv2/DINOv3/CLIP); frame video memuat kompresi codec nyata; loss kontrastif lintas-modalitas. Inferensi **satu frame tengah** per video. Augmentasi kompresi sintetis (HEIF/WebP) memberi gain jauh lebih kecil daripada data video nyata | Abstrak; §3.2; Tabel 3 dan Tabel 5 (hlm. 8); inferensi satu frame (hlm. 7) | Mendukung pendekatan **tingkat frame** untuk video dan menunjukkan kompresi nyata lebih berguna daripada simulasi. Tidak mengukur CRF H.264 bertingkat |
| **CAFRL**, arXiv 2608.28685v3, "A Controlled, Internally Audited Negative Result: ... H.264 Compression Levels ..." | Deepfake wajah (FaceForensics++), H.264 CRF 0–40. Melatih pada **level H.264 nyata** mengungguli JPEG pada PSNR yang sama sebesar 7,48 poin di CRF 40; menambah data CRF 40 ke pelatihan menambah 1,88 poin; modul frekuensi tidak terbukti membantu. **Batasan mereka sendiri: trunk foundation model dan video difusi belum diuji** | Abstrak; §IX-F butir (v) dan (vi) (hlm. 18) | Mendukung B1 (latih pada kompresi nyata). Celah yang mereka sebut sendiri: foundation-model + video difusi |
| **RPG**, arXiv 2611.14941v1, "Reality Perception Gap" | 18 detektor pada video yang melewati rantai re-encode platform; tidak ada yang menangkap >15% fake pada FPR 1%; probe fitur foundation (UFD, RINE, GenD) <0,60 AUC; WaveRep jatuh ke chance dalam 5 re-encode; menyerukan **pelatihan sadar-kompresi** | Abstrak; §4 (hlm. 6–7); §5 (hlm. 8) | Menunjukkan masalahnya nyata dan terbuka. Dataset dan protokolnya berbeda dari kita |
| **Punctum**, arXiv 2612.05684v3 | DINOv2 + kepala linear 72,90 AUC → 84,63 dengan Punctum (AIGVDBench). **ReStraV rata-rata 40,01 AUC pada AIGVDBench closed-source, 90,28 pada GenVidBench** | Gambar 1 (hlm. 1); Tabel 2 dan Tabel 3 (hlm. 7) | Bukti independen: ReStraV tidak stabil lintas dataset (konsisten dengan temuan kita). Tidak menguji kompresi |
| **RA-Bench**, arXiv 2608.14391v2 | Transkode VP9 (CRF 36) → H.264 (CRF 28) menurunkan rata-rata AUC detektor tradisional 51,4 → 48,5; simulasi penuh 47,3; peringkat detektor berubah (Spearman 0,07) | §4.3.3 (hlm. 23); Lampiran D.3, Tabel 30 (hlm. 61) | Detektor lain sudah di dekat chance sebelum kompresi; bukan perbandingan langsung |

Sudah dikenal sebelumnya (CLAUDE.md): MTOR (H.264 QP), Cakiroglu dkk. (CRF 23), Michels dkk., MOTSR, V-PVP.

## 2. Apa yang ditunjukkan literatur
1. Detektor berbasis frame dari fitur foundation (DINOv2/CLIP) adalah garis dasar yang kuat dan umum dipakai untuk video (VINA, Punctum); ReStraV bukan satu-satunya cara memakai DINOv2.
2. Melatih dengan kompresi nyata lebih baik daripada augmentasi sintetis (VINA Tabel 5; CAFRL).
3. Loss konsistensi berpasangan bersih-vs-terdegradasi pada fitur beku DINOv2 meningkatkan ketahanan **pada gambar** (DCPT).

## 3. Celah (dalam pencarian ini, bukan klaim "pertama")
Dalam kueri di atas **tidak ditemukan** karya yang menggabungkan: (a) fitur beku DINOv2 pada **video yang sepenuhnya dihasilkan AI**, (b) **pasangan asli vs versi H.264 dengan CRF bertingkat** sebagai pelatihan konsistensi, (c) **kontrol jalan pintas** (metadata, satu frame, urutan frame diacak, wadah diseragamkan), dan (d) perbandingan terhadap ReStraV. Pencarian lebih luas wajib dilakukan sebelum celah ini ditulis di Bab 1.

## 4. Usulan arah (belum disetujui)
**Metode:** detektor tingkat frame di atas DINOv2 beku (kepala linear/MLP kecil, boleh dalam bentuk projector), diperluas dengan **pelatihan konsistensi berpasangan asli-vs-H.264 ala DCPT**, dengan skor video = rata-rata skor beberapa frame. ReStraV (B0) dipertahankan sebagai **pembanding dan objek analisis**; pelatihan pada video terkompresi (B1) sebagai kontrol sederhana.

**Peringatan jujur dari data kita sendiri (docs/11, docs/12):**
- Untuk **satu frame**, melatih pada CRF 35 hampir tidak lebih baik daripada transfer dari video bersih (dalam-gabungan 0,888 vs 0,882; Veo3 0,852 vs 0,841). Jadi ruang perbaikan oleh pelatihan sadar-kompresi pada detektor tampilan **kecil (≈0,01) pada pengaturan ini**; DCPT mendapat gain besar karena baseline-nya runtuh (86→52 pada JPEG QF30), sedangkan baseline kita tidak runtuh.
- Ruang perbaikan terbesar ada pada ReStraV (±0,08 pada dalam-gabungan), tetapi hasilnya tetap di bawah satu frame.
- Penurunan terbesar yang terukur pada satu frame adalah −0,047 (CRF 35, 256 px). Kondisi lebih berat (CRF 40–51, resolusi lebih rendah, rantai re-encode ala RPG) **belum diuji**; di sanalah konsistensi berpasangan baru mungkin berarti. Ini harus diuji dengan pra-registrasi, bukan diasumsikan.
- Belum ada hasil terdaftar untuk metode ini. Semua angka satu frame di atas berasal dari baseline, bukan dari metode yang dirancang dan dikunci lebih dulu.

**Usulan eksperimen berikutnya (butuh pra-registrasi baru dan izin):** (1) tambah kondisi kompresi lebih berat (mis. CRF 45 dan 51) pada data DecepTIV seragam yang sudah ada (±1,5 jam per kondisi); (2) bandingkan satu frame bersih-latih, B1, dan konsistensi berpasangan (DCPT-gaya) di semua CRF; (3) konfirmasi di dataset lain (CoCoVideo) sebelum klaim apa pun.

## 5. Yang belum diketahui
Angka persis di tabel yang tidak dikutip di atas (Tabel lain di tiap paper) belum diperiksa `[cek PDF]`; apakah ada karya yang lebih dekat di luar indeks arXiv; apakah dosen menyetujui pergeseran metode dari ReStraV ke detektor tingkat frame.
