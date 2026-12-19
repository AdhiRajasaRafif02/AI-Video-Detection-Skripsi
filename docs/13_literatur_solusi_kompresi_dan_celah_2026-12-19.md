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

## 4. Usulan arah (belum disetujui; direvisi setelah memeriksa ruang perbaikan, jejak versi awal ada di commit `b363c33`)

**Ruang perbaikan (headroom) dari data sendiri (deskriptif; tiap baris membandingkan dua model berbeda: dilatih pada CRF 35 dan diuji CRF 35 [docs/11 §8], dikurangi dilatih bersih lalu diuji CRF 35 [docs/12 §6]):**

| Metode | dalam-gabungan | lintas-Veo3 |
|---|---|---|
| Satu frame | 0,888 − 0,882 = **0,005** | 0,852 − 0,841 = **0,010** |
| Fusi | 0,895 − 0,887 = 0,008 | 0,860 − 0,846 = 0,014 |
| **ReStraV (B0)** | 0,829 − 0,746 = **0,083** | 0,745 − 0,681 = **0,064** |

Hanya ReStraV melewati δ = 0,03. Perbaikan sadar-kompresi pada detektor satu frame punya langit-langit ≈ 0,01 pada pengaturan ini, jadi menjadikannya solusi utama mengulang masalah H1/projector (solusi untuk penurunan yang nyaris tidak ada).

**Usulan utama (selaras dengan arah yang disepakati mahasiswa dan topik yang sudah disetujui):**
- **Metode dasar:** ReStraV (Internò dkk., NeurIPS 2025).
- **Masalah terukur (terdaftar):** ReStraV yang dilatih pada video bersih turun jelas pada CRF 35, −0,090 [−0,118; −0,061] pada dalam-gabungan (`docs/12` R1). Pada Veo3 tidak konklusif.
- **Solusi yang diuji:** pelatihan konsistensi berpasangan asli-vs-H.264 pada fitur ReStraV/projector (ide P3, kini punya rujukan: DCPT, arXiv 2604.10102, §III-B Pers. 3–5).
- **Langit-langit yang harus dikatakan terang-terangan:** paling baik, perbaikan mengembalikan ReStraV mendekati tingkat bersihnya (0,835 dalam-gabungan; 0,714 Veo3). Ia **tidak** mengangkat ReStraV di atas satu frame. Satu frame menjadi kontrol yang dilaporkan, dan penguji akan bertanya "kenapa tidak satu frame saja?". Jawaban jujur: satu frame nyaris tidak perlu diperbaiki (ruang ≈ 0,01, itu sendiri temuan), sedangkan ReStraV membaca sinyal urutan frame yang nyata (G2) dan penurunannya bisa diperbaiki.

**Catatan sebelum DCPT dikutip di Bab 2 `[cek PDF]`:** pada Pers. 3 DCPT, CE tampilan terdegradasi ikut dalam L_cls, sehingga baris Tabel II dengan λ = 0 mungkin hanya augmentasi; baseline Tabel I (52,3 pada JPEG QF30) tampak dilatih bersih. Bila benar, +9 poin DCPT bercampur antara augmentasi dan konsistensi. Karena itu setiap uji yang didaftarkan wajib menyertakan kontrol **CE bersih + CE CRF 35 tanpa suku konsistensi**.

**Syarat pra-registrasi berikutnya (belum dijalankan):**
1. Kontrol augmentasi-saja di samping B0 dan B1.
2. Uji pada tingkat kompresi yang **tidak dipakai melatih** (mis. CRF 45: encode baru ±1,5 jam). Tanpa itu "solusi" hanya berarti dilatih pada kondisi uji.
3. Hasil berstatus "kandidat" saja, karena 418 pasangan uji sudah pernah dilihat; konfirmasi butuh generator lain (unduhan, perlu izin) atau CoCoVideo.
4. Versi murah di berkas h5 yang ada: MLP 21 fitur dengan CE(bersih) + CE(CRF 35) + λ·KL simetris (stop-gradient pada sisi bersih); dalam ablasi DCPT, konsistensi prediksi saja adalah varian terkuat.

**Pembanding yang tetap dilaporkan:** detektor satu frame (DINOv2 beku), B1 (latih pada video terkompresi). Pengayaan detektor tingkat frame (rata-rata beberapa frame, kepala projector) hanya sebagai kontrol, bukan klaim.

## 5. Yang belum diketahui
Angka persis di tabel yang tidak dikutip di atas (Tabel lain di tiap paper) belum diperiksa `[cek PDF]`; apakah ada karya yang lebih dekat di luar indeks arXiv; apakah dosen menyetujui pergeseran metode dari ReStraV ke detektor tingkat frame.

## 6. Koreksi dan pembaruan (19 Des 2026, sore; teks di atas dibiarkan sebagai jejak)
Hasil uji terdaftar `docs/14` mengubah dua hal di §4:
1. **Solusi yang didukung data adalah melatih dengan salinan terkompresi, bukan suku konsistensi.** Pada CRF 45 (tidak pernah dipakai melatih), augmentasi-saja memulihkan +0,115 dan konsistensi menambah hanya +0,0045 [+0,0027; +0,0062] di atas itu (docs/14 §7). Catatan `[cek PDF]` soal DCPT terjawab untuk kasus ReStraV: kontrol augmentasi-saja menjelaskan hampir semuanya.
2. **Jawaban "satu frame hampir tidak perlu diperbaiki" (ruang ≈ 0,01) hanya berlaku di CRF 35.** Di CRF 45 satu frame turun −0,082 [−0,099; −0,064] (dalam-gabungan) dan melatih dengan salinan terkompresi tidak membantunya (+0,004; lintas-Veo3 −0,023). Jawaban yang jujur atas "kenapa tidak satu frame saja?": satu frame tetap lebih kuat di semua kondisi yang diuji (CRF 45: 0,851 vs 0,751), jadi ReStraV tidak bisa dipertahankan dengan alasan akurasi; alasannya harus lain (mis. membaca sinyal urutan frame, G2) dan keputusannya ada pada dosen.
Risiko kebaruan: melatih dengan data terkompresi adalah praktik umum (CAFRL, VINA; RPG menyerukannya). Kontribusi yang bisa dipertahankan hanya pengaturannya (fitur lintasan DINOv2 beku, video AI penuh, CRF bertingkat, kontrol jalan pintas) dan temuan bahwa konsistensi nyaris tidak menambah di atas augmentasi-saja untuk fitur lintasan; tulis "dalam pencarian kami belum ditemukan", bukan "belum pernah dilakukan".


## 7. Pilihan "berbasis codec/bitstream": tiga paper dibaca (19 Des 2026, sore; teks via alphaXiv, halaman menurut penomoran teks yang dibaca)
Status: bacaan nyata; penilaian kelayakan adalah usulan asisten, belum disetujui; belum ada eksperimen sendiri. Ketiganya sebenarnya **tiga ide berbeda** yang sama-sama berkaitan dengan codec:

| Paper | Sebenarnya apa | Bukti dan lokasi | Catatan untuk skripsi ini |
|---|---|---|---|
| **CoDe**, arXiv 2611.22996v1 ("The Rhythm of Generated Video") | Membaca **ukuran bit per frame** dari bitstream; generator latent (stride 4/8) meninggalkan "denyut" periodik. Tanpa pelatihan: AUC 0,84–0,94 (abstrak, hlm. 1); QP 22→37: 0,92→0,80 (Tabel 3, hlm. 6) | Syarat: re-encode konstan-QP, satu I-frame lalu P-frame (§5, hlm. 4). **"Delivery-style encodes with rate control and B-frames erase the per-frame pulse in 14 of 15 tested cases"** (hlm. 2). Pada DeepAction dengan format dikontrol, piksel (UnivFD) mengungguli bitstream: **balanced accuracy** 90,5 vs 69,9–74,1 (Tabel 7, hlm. 7). Dataset kecil (20 vs 20 klip per generator) | Pengaturan kita (CRF, B-frame aktif, 256 px) kemungkinan menghapus sinyalnya. Tidak cocok sebagai metode utama |
| **VAE Rhythm**, arXiv 2611.21114v1 | **Bukan bitstream; domain piksel.** Rekonstruksi dengan VAE 3D kausal dari berbagai offset awal; error reconstruksi berosilasi dengan periode grup. Zero-shot AUROC: Open-Sora 77,0, HunyuanVideo 1.5 76,7, Veo 3.1 57,9 (480p) / 73,4 (720p) (Tabel 1, hlm. 4) | Re-encode H.264 tidak menimbulkan ritme pada video asli (hlm. 2). **Batasan yang dinyatakan penulis sendiri: re-encode kuat atau konversi fps dapat melemahkan ritme (§6, hlm. 8).** Uji ketahanannya hanya sampai x264 CRF 38 pada 250 klip DF26 (Gambar 7, hlm. 8; angka dari grafik tidak dibaca); kondisi skripsi ini (CRF 35/45 pada 256 px) berada di wilayah yang diperkirakan paling lemah. Sebagai plug-in menaikkan ReStraV (Tabel S7, hlm. 23). Gain mengikuti seberapa terukur ritmenya pada generator itu (r = 0,89, Gambar 6a) dan baru positif bila AUROC zero-shot > ≈55%; detektor lemah mendapat gain lebih besar (r = −0,95, Gambar 6b). Detektor kuat: pada DF26 naik jelas (CaDet +6,7/+4,4; Effort +10,0/+7,3; Tabel 3 hlm. 7), pada kolom AIGVDBench/2026 hanya −1,8 sampai +0,1 Butuh resolusi asli: pada 256p AUROC Sora 72 vs 90 pada resolusi asli (hlm. 4) | Satu-satunya yang layak diuji kelayakannya, sebagai pendamping. **Data seragam kita (crop persegi 256 px, 24 fps) tidak cocok**; perlu pemrosesan ulang dari video asli. Kebaruan "ReStraV + plug-in ritme" sudah ada di paper ini |
| **Phantom Robustness**, arXiv 2612.06432v1 | **Studi serangan adversarial** pada detektor vektor gerak (STREAM-MV, MV-MobileNet, Codec-MV), bukan metode ketahanan kompresi | AUC bersih: MV-MobileNet 0,99/0,90, STREAM-MV 0,95/0,82, Codec-MV 0,82/0,63 (GenVidBench/AIGVDBench; Tabel 1, hlm. 5). **Detektor dikalibrasi untuk satu pengaturan encoder: pada pengaturan lain hanya 61% (STREAM-MV), 40% (Codec-MV), dan 55% (MV-CNN) dari klip bersih yang ditandai tetap ditandai** (hlm. 11; bukan AUC). Fitur gerak sensitif pada pengaturan waktu frame (Lampiran B.1, hlm. 31) | Rapuh tepat pada kondisi yang kita teliti (pengaturan codec berbeda). Tidak cocok sebagai metode utama; kelompok penulis sama dengan Cakiroglu dkk. yang sudah dikutip |

**Temuan sampingan penting (independen dari data kita):** ReStraV lemah di benchmark lain. VAE Rhythm Tabel 2 (hlm. 6): ReStraV AUROC 52,2 / 50,0 / 48,6 pada AIGVDBench (open / unseen / closed). Phantom Tabel 1 (hlm. 5): ReStraV 0,93 (GenVidBench) dan 0,65 (AIGVDBench) vs CLIP linear probe 0,99 dan 0,96. Penguji yang membaca literatur 2026 bisa menanyakan ini; sejalan dengan Punctum (Tabel 2, hlm. 7). **Catatan protokol:** VAE Rhythm menjalankan semua detektor pada 8 frame dari cache 256² dan melatih di Open-Sora saja; Phantom menghitung ReStraV pada 11 frame 8 fps, bukan 24 frame dalam 2 detik (hlm. 33). Jadi keduanya bukan sampling asli ReStraV; temuan tetap menjadi risiko seminar, tetapi penguji bisa mengangkat soal protokol dari kedua sisi. **Mendukung pilihan 1:** probe linear CLIP dengan rata-rata frame (hampir sama dengan detektor satu frame) mencapai 0,99/0,96 vs ReStraV 0,93/0,65 pada Phantom Tabel 1 (hlm. 5), independen dari data kita; relevan untuk keputusan dosen nomor 1 (docs/08 §12).

**Penilaian kelayakan (usulan):** bukan metode utama. Hanya VAE Rhythm yang layak dicoba, sebagai uji kelayakan kecil dan pendamping ReStraV, dengan syarat: (1) pra-registrasi baru; (2) video diproses ulang dari aslinya pada resolusi dan fps asli; (3) VRAM GTX 1650 4 GB dan waktu per video diukur dulu (belum diketahui); (4) ekspektasi jujur: zero-shot 0,58–0,77 pada generator mirip milik kita, di bawah satu frame (0,88); gain plug-in kecil pada detektor kuat.

**Gerbang sebelum VAE Rhythm boleh dijalankan (setelah bimbingan, bukan sekarang):** (a) permintaan unduh bobot VAE (ukuran dicek dari sumber resmi dulu, tidak ditebak); (b) pra-registrasi baru; (c) video asli pada resolusi dan fps asli, dan **periksa fps sumber per kelas di `metadata_video.csv` lebih dulu**: bila video asli 25/30 fps, re-encode seragam 24 fps menjatuhkan frame secara periodik dan dapat menciptakan ritme palsu periode 5 pada klip asli (skor P_pk memindai periode 2,5–9); (d) ukur biaya nyata di GTX 1650 (24 lintasan VAE per klip). Kebaruan "ReStraV + plug-in ritme" sudah ada di paper itu (Tabel S7); celah yang mungkin tersisa hanya perilakunya pada CRF bertingkat sampai 45, tulis "dalam pencarian kami belum ditemukan".

