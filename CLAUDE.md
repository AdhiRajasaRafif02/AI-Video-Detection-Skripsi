# CLAUDE.md — Skripsi: Deteksi Video AI pada Kondisi Kompresi H.264

File ini dibaca otomatis oleh Claude Code setiap sesi. Isinya ringkasan status terkini dan aturan kerja. Detail lengkap ada di folder `docs/`.

## Tentang proyek

- **Mahasiswa:** Adhi Rajasa Rafif
- **Bahasa kerja:** Bahasa Indonesia. Istilah teknis bahasa Inggris boleh dipakai, tapi jelaskan dengan bahasa sederhana. Mahasiswa ingin memahami *proses dan alasannya*, bukan hanya istilah.
- **Topik:** apakah detektor video AI masih bisa membedakan video asli dari video buatan AI ketika **kedua kelas** sama-sama dikompresi H.264 (beberapa tingkat CRF). Metode dasar: **ReStraV** (Internò dkk., NeurIPS 2025), yaitu DINOv2 → lintasan embedding → distance & curvature → 21 fitur → MLP.
- **Arah skripsi:** (1) eksperimen ReStraV + DINOv2 pada video terkompresi, lalu (2) mengembangkan peningkatan metode dan membuktikannya lewat eksperimen ulang.

## Status terkini (perbarui bagian ini setiap ada perubahan)

**Terakhir diperbarui:** 19 Desember 2026 (pagi: hasil re-encode seragam DecepTIV)

| Hal | Status |
|---|---|
| Topik dan fokus ReStraV | Disepakati mahasiswa. Fokus dipersempit dari "ReStraV vs MISLnet" menjadi ReStraV saja |
| Kritik dosen: "hanya eksperimen, bukan membuat sesuatu" | Dijawab dengan usulan projector konsisten-kompresi (belum disetujui) |
| Usulan metode | **Projector** (lapisan linear terlatih) di antara DINOv2 dan perhitungan geometri, dilatih dengan BCE + loss konsistensi berpasangan (video asli vs versi H.264). Model: B0, B1, P2, P3 (utama), P4 (varian kontrastif). **Usulan, belum disetujui dosen** |
| Bimbingan 21 Nov 2026 | Dosen menanyakan: kenapa namanya projector, berapa node, efek sebelum/sesudah, works tanpa contrastive loss?, apakah contrastive learning?, referensi matematisnya. Jawaban lengkap di `docs/02_riset_projector_2026-11-21.md` |
| Tugas dosen: studi literatur metode berbasis vektor untuk Bab 1 | **Draf pertama selesai (21 Nov 2026)** di `docs/05_studi_literatur_bab1_2026-11-21.md`. Keberadaan referensi terverifikasi, tetapi isi dan lokasi (halaman/persamaan) paper selain ReStraV belum dicek di PDF (ditandai `[cek PDF]`). Interpretasi "berbasis vektor" belum dikonfirmasi dosen |
| Dataset | ComGenVid dicek 22 Nov: 5.100 video (MSVD real 1.700, Sora 1.700, VEO3 1.700), 28,18 GB, diunduh ke `D:\Skripsi\data\comgenvid` (di luar repo). Ada perbedaan sistematis antar kelas (bitrate, FPS, resolusi, 29 Sora ber-watermark [asal klaim ini belum tertelusur; tidak ada daftar file]): risiko jalan pintas. Probe 18 Des: metadata teknis saja (FPS + durasi + frame) memisahkan kelas pada AUROC **1,000** |
| Setup ReStraV | Kode resmi commit `c51ee52` disalin ke `eksperimen/restrav_reproduksi/upstream/`; versi lokal (PyAV, batch per video, cuda:0) dan catatan perubahan di `PERUBAHAN.md`. Lingkungan `.venv` (torch 2.5.1 cu121). Kode resmi memakai CLS+patch **98.688-D** (257×384 pada 224×224), sedangkan teks paper menulis 75.648-D dan tidak konsisten secara internal (lihat PERUBAHAN.md) |
| Eksperimen nyata | Fitur 5.100/5.100 video asli terekstrak. **Run 1** (reproduksi `train.py` apa adanya): AUROC 0,834. **Run 2 = B0 protokol bersih** (split tetap berkelompok per YouTube ID 60/20/20, normalisasi dari train, bobot kelas, τ dari val, 5 seed): **AUROC 0,834 ± 0,004** (MSVD vs Sora 0,824, MSVD vs VEO3 0,845), balanced acc 0,748 ± 0,010. Uji kebenaran `uji_b0.py` lulus. **Run 3 (split v2, 7 klip dikeluarkan: durasi < 2 s atau FPS < 11,5): 0,8351 ± 0,0027** (angka B0 yang dipakai). **B0-CLS (Run 4): 0,776 ± 0,003** (selisih −0,06 dari B0). B0 tetap 0,81–0,87 pada subset FPS/resolusi dicocokkan (tanpa CI). Jalan pintas codec belum tersingkir; protokol belum dikonfirmasi dosen. Rincian di `eksperimen/restrav_reproduksi/HASIL.md`. Simulasi sintetis di `eksperimen/` bukan hasil skripsi |
| Perkembangan sejak 22 Nov | Mahasiswa menyatakan (18 Des 2026) **belum ada perkembangan** (bimbingan, persetujuan dosen, keputusan) sejak 22 Nov |
| Kesiapan seminar proposal | **Telaah kritis dibuat 18 Des 2026** di `docs/06_kesiapan_seminar_proposal_2026-12-18.md` (draf, menunggu jawaban mahasiswa). Lubang terbesar: H1 (kompresi menurunkan B0) belum diukur sama sekali; baseline B0 (CLS+patch) tidak sebanding dengan projector berbasis CLS; "source" sudah terkompresi berbeda per kelas. Mahasiswa berencana menulis Bab 1–3 di chat lain |
| Pilot H1 (gerbang keputusan) | **Selesai 18 Des 2026, hasil: TIDAK KONKLUSIF** menurut `docs/07` §6 (aturan dikunci sebelum hasil, commit `705909e`). AUROC B0 (test, 1.019 video, 2.000 resampel): source 0,8376; CRF 0 0,8376; CRF 10 0,8394; CRF 20 0,8371; CRF 30 0,8327; **CRF 40 0,7985**; Δ(40) = **−0,039 [−0,0585; −0,0202]** (batas atas CI tidak di bawah −δ = −0,03). Datar sampai CRF 30 (\|Δ\| ≤ 0,005), turun hanya di CRF 40; lebih besar di MSVD vs VEO3 (−0,051) daripada vs Sora (−0,027) (eksploratif). Gap curvature mengecil (+5,91° → +4,45°). Bitrate per kelas berbeda di tiap CRF. Rincian: `HASIL.md` Run 5, `docs/07` §10. **Langkah menurut `docs/07` §9: satu pengulangan pada val+test gabungan (±2.037 video), belum dijalankan** |
| Karya dekat | Cakiroglu dkk. (arXiv 2606.31004v2) dan MTOR (2610.06378v1) dibaca dari teks (alphaXiv). **Temuan nyata: mean curvature real (100,05°) LEBIH TINGGI daripada AI (94,14°) di source, berlawanan dengan premis paper (`docs/07` Perubahan 5).** Michels dkk. 2026 (arXiv 2607.00948v2, audit bias sampling/gerak ReStraV; judul terverifikasi di OpenAlex) juga dibaca dari teks. Paragraf kebaruan jangan ditulis sebelum pencarian literatur lebih luas. Angka paper ReStraV difinalkan di `docs/08` §5 (Tabel 1 hlm. 6: Acc 94,17 / AUROC 98,63; abstrak 97,17 tidak konsisten) |
| Jawaban 6 pertanyaan (18 Des) | Tanggal seminar belum diketahui (kemungkinan akhir Des/awal Jan; secepatnya). Panduan prodi ada (zip `Seminar_proposal_rafif`: pedoman UI 2025, template TA, contoh proposal Teknik Komputer FTUI). Bimbingan berikutnya hari ini/paling lambat minggu depan. Penguji menurut mahasiswa: Dr. Eng. Mia Rizkinia, S.T., M.T. (belum dikonfirmasi apakah juga pembimbing). Dataset: ComGenVid, mahasiswa terbuka menambah; Sora ber-watermark boleh dipakai. GPU: hanya GTX 1650 4 GB; terukur cukup, sewa tidak disarankan (`docs/08` §9) |
| Uji kandidat pembaca lintasan (docs/09) | **Selesai 18 Des, klaim dicabut.** Model yang belajar dari lintasan CLS mendapat AUROC test 0,9948 (B0 0,8376), tetapi baseline hanya-tampilan-frame (Z0) juga 0,9948: pemisahan berasal dari tampilan/isi frame, bukan gerakan. Tidak bisa dijadikan solusi. **Temuan: pada ComGenVid statistik tampilan CLS (mean+std atas waktu) memisahkan kelas ≈ 0,995 dan tahan sampai CRF 40; uji pasca-hoc (eksploratif, di luar docs/09): regresi logistik pada CLS satu frame saja 0,990–0,991 (frame tengah/pertama), rata-rata 24 frame 0,993. README tidak menyatakan isi dicocokkan antar kelas.** Kontrol FPS/resolusi tidak menangkap ini. Rincian: `HASIL.md` Run 6 |
| Rancangan inti | Usulan `docs/08` §7 (B0, B0-CLS, H1, B1, P3, P2, batas atas di CRF terberat; P-A pembanding klasik; sisanya opsional). **Usulan, belum disetujui dosen** |
| Probe DecepTIV tahap 1 (docs/10) | **Selesai 19 Des (hasil nyata; dataset = usulan, belum disetujui dosen).** Subset Real + HunyuanVideo + Open-Sora (latih) dan Veo3-T2V (uji lintas-generator), 4.066 video, aturan dikunci sebelum fitur (`39cee28`, `b8c6fcb`). AUROC lintas-Veo3: metadata 0,995; satu frame 0,888; **B0 0,687 [0,650; 0,721]**; B0 urutan diacak 0,596; B0-CLS 0,673. **G1 gagal** (0,687 < 0,70), **G2 terpenuhi** (urutan frame penting: +0,091 [+0,051; +0,130], beda dari ComGenVid), **G3 gagal** (satu frame mengungguli B0 ≈ 0,20), **G4 terpicu** (metadata 1,000 → wajib re-encode seragam). Audit kebocoran split bersih (deskriptif). Keputusan docs/10 §6: **tidak mengunduh generator lain dan tidak menjalankan H1 di DecepTIV** tanpa pra-registrasi baru + keputusan mahasiswa/dosen; pilihan: analisis dalam-generator atau CoCoVideo (mahasiswa mengirim permintaan akses sendiri; belum). Batasan: M1 juga bisa memakai artefak codec; crop persegi bukan kode asli. Rincian: `docs/10` §8, `HASIL.md` Run 7 |
| Re-encode seragam DecepTIV (docs/11) | **Selesai 19 Des (hasil nyata; dataset tetap usulan, belum disetujui dosen).** Semua 4.066 video disamakan (256×256, 24 fps, 60 frame, H.264) pada CRF 0 dan CRF 35; aturan dikunci sebelum encode (`3a6e58e`). Lintas-Veo3: metadata 0,995 → 0,656 (jalan pintas wadah netral); satu frame 0,888 → 0,882 / 0,852 (**tidak turun setelah wadah disamakan: kekuatannya dari tampilan generator**); **B0 0,714 / 0,745** (G1′ terpenuhi, G2′ terpenuhi); **G3′ gagal** (satu frame masih unggul 0,17 / 0,11); **fusi tampilan+lintasan (Q4) gagal** (tidak menambah di atas satu frame). Ketahanan CRF 35 (**dilatih dan diuji pada kondisi yang sama; transfer latih-bersih → uji-terkompresi belum diuji di DecepTIV**): B0 tahan (Δ −0,006 dalam-gabungan, +0,031 lintas-Veo3), satu frame turun 0,03–0,04. Cabang aturan: **tidak ada metode berbasis lintasan yang terbukti; skripsi dibingkai ulang sebagai evaluasi terkontrol (audit jalan pintas + ketahanan kompresi), dibawa ke bimbingan.** Rincian: `docs/11` §8, `HASIL.md` Run 8 |
| Judul, CRF final, persetujuan metode | Belum final |

## Peta repo

| Path | Isi |
|---|---|
| `docs/00_KONTEKS_DAN_PROGRES.md` | **Dokumen konteks utama dan terlengkap.** Kronologi, arahan dosen, penjelasan ReStraV, usulan metode, hipotesis, rancangan eksperimen, literatur, risiko. Baca ini dulu untuk tugas yang menyangkut substansi |
| `docs/01_ringkasan_bimbingan_2026-11-13.md` | Bahan bimbingan 13 Nov: inti penelitian, hipotesis H1–H3, rancangan model, pertanyaan untuk dosen |
| `docs/02_riset_projector_2026-11-21.md` | Jawaban 6 pertanyaan dosen soal projector, lengkap dengan lokasi di referensi (bagian/persamaan/halaman), hasil simulasi, dan revisi desain |
| `docs/03_penjelasan_konsep.md` | Penjelasan sederhana konsep-konsep yang pernah ditanyakan mahasiswa (vektor, geometri, projector, loss, backprop, training, AUROC) |
| `docs/04_log_bimbingan.md` | Log kronologis bimbingan dan keputusan |
| `docs/05_studi_literatur_bab1_2026-11-21.md` | Draf studi literatur metode berbasis vektor (UnivFD, Cozzolino, ReStraV, D3, SPLIT, TRACE), celah kompresi, daftar `[cek PDF]` |
| `docs/06_kesiapan_seminar_proposal_2026-12-18.md` | **Baca sebelum menulis Bab 1–3.** Telaah kritis (lubang desain B1–B10 diurutkan), inkonsistensi antar dokumen, daftar komponen seminar proposal, pertanyaan terbuka untuk mahasiswa |
| `docs/07_pra_registrasi_pilot_H1_2026-12-18.md` | **Aturan keputusan pilot H1 (dikunci sebelum hasil kompresi)**, perubahan setelah pra-registrasi, rencana cadangan per hasil |
| `docs/08_rancangan_inti_dan_jawaban_2026-12-18.md` | Jawaban atas telaah `docs/06` (source, batas atas, angka paper, karya dekat, cakupan inti, desain projector, dataset/GPU, kepatuhan AI) dan bahan bimbingan satu halaman |
| `docs/09_pra_registrasi_kandidat_pembaca_2026-12-18.md` | Pra-registrasi dan hasil uji kandidat pembaca lintasan CLS (klaim dicabut) |
| `docs/10_pra_registrasi_probe_DecepTIV_2026-12-18.md` | Pra-registrasi aturan go/no-go probe DecepTIV (dikunci sebelum fitur) dan hasilnya (§8) |
| `docs/11_pra_registrasi_reenkode_seragam_2026-12-19.md` | Pra-registrasi re-encode seragam DecepTIV (CRF 0 dan 35; dikunci sebelum encode) dan hasilnya (§8) |
| `referensi/daftar_referensi.md` | Daftar paper dengan tautan dan catatan relevansi |
| `eksperimen/restrav_reproduksi/` | Kode ReStraV resmi (`upstream/`) + versi lokal untuk ComGenVid: `restrav_lokal.py`, `ekstrak_fitur.py`, `train_lokal.py`, protokol B0 (`buat_split.py`, `train_b0.py`, `uji_b0.py`, `split/`), `PERUBAHAN.md`, dan `HASIL.md` (catatan setiap run) |
| `eksperimen/persiapan_data/` | `unduh_comgenvid.py` |
| `eksperimen/simulasi_projector/` | Simulasi sintetis B0–P4 (PyTorch). Ilustrasi mekanisme saja |
| `eksperimen/simulasi_noise_curvature/` | Simulasi: noise per-frame menarik curvature ke ~120° |

## Aturan kerja untuk Claude

1. **Bedakan status dengan tegas:** hasil yang sudah dilakukan, fakta dari literatur, usulan asisten, arahan dosen (menurut cerita mahasiswa), dan hal yang belum diketahui. Jangan ubah usulan menjadi "keputusan" tanpa konfirmasi mahasiswa.
2. **Jangan mengarang** hasil eksperimen, persetujuan dosen, metadata dataset, atau klaim novelty "pertama". Angka simulasi sintetis tidak boleh disebut hasil skripsi.
3. **Setiap argumen ilmiah wajib punya referensi dengan lokasinya** (bagian, persamaan, tabel, halaman). Mahasiswa meminta tidak ada celah logika. Kalau lokasi belum diverifikasi dari sumber, katakan demikian.
4. **Hal yang sudah dikoreksi, jangan diulang:**
   - ReStraV asli memakai CLS + patch token (teks paper menulis 75.648-D tetapi tidak konsisten dengan 224×224; kode resmi menghasilkan 98.688-D dan reproduksi mengikuti kode; lihat `eksperimen/restrav_reproduksi/PERUBAHAN.md`). CLS-only (384-D) adalah varian yang harus disebut sebagai varian.
   - Projector tidak memakai bias (bias hilang di Δz). Versi 384→128 = 49.152 bobot, bukan 49.280.
   - Desain P3 **bukan** contrastive learning.
   - MTOR (2026) sudah memakai ReStraV sebagai baseline di bawah gangguan, termasuk H.264 dengan QP (bukan CRF). Jangan klaim sebagai yang pertama menguji ReStraV pada kompresi.
5. **Prioritas ringan dan realistis untuk skripsi**, tetapi tetap jujur soal biaya ekstraksi DINOv2 dan storage.
6. Penelitian ini **computer vision / video forensics**, bukan NLP.
7. **Cara kerja model (revisi mahasiswa 18 Des 2026):** Sonnet dengan effort high mengerjakan semua tugas, dan tool `advisor` (diharapkan Opus) dikonsultasikan di setiap prompt: sebelum pekerjaan substantif dan sebelum menyatakan selesai. Di awal tugas eksperimen cukup cek singkat (model, ada tidaknya advisor); kalau tool advisor tidak tersedia di sesi, katakan di awal. Tabel model/effort per jenis tugas yang lama sudah digantikan.
8. **Sikap terhadap mahasiswa:** kritis seperti dosen penguji atau praktisi bidang ini. Kalau ada yang janggal, lemah, atau berpotensi ditanyakan saat seminar/sidang, katakan dan ajak brainstorming; jangan menyetujui begitu saja.
9. **Penggunaan AI (Pedoman UI 2025, di zip `Seminar_proposal_rafif`):** AI hanya alat bantu kebahasaan, tidak boleh menggantikan penulis (§4.1 butir 4, hlm. 29); dilarang mengunggah TA/manuskrip belum terbit ke platform AI berbobot tertutup (§4.1 butir 8, hlm. 30); wajib halaman pernyataan penggunaan AI (butir 9); penggantian penulis dengan AI = pelanggaran berat (§4.4 butir 2, hlm. 32); aturan prodi lebih rinci mungkin ada dan belum diketahui. **Pembaruan 18 Des 2026 (pernyataan mahasiswa, belum tertulis di repo):** pembimbing sendiri yang meminta/mengizinkan bantuan AI (beliau juga memakainya), dan aturan terbaru Teknik Komputer FTUI dari dosen tidak memuat batasan tersebut; syarat dari pembimbing: mahasiswa memahami isinya sendiri. **Konsekuensi untuk Claude:** boleh membantu menyusun draf bila diminta, dengan syarat mahasiswa memeriksa, memahami, dan menulis ulang dengan kata sendiri; selalu sertakan lokasi sumber; ingatkan bahwa Pedoman UI tingkat universitas tetap ada dan halaman pernyataan penggunaan AI wajib diisi jujur. Saran: simpan persetujuan pembimbing secara tertulis (chat/email) sebagai bukti bila ditanyakan penguji. Jangan mengunggah naskah belum terbit ke platform lain tanpa cek.
10. **Jangan klaim "pertama"** sebelum pencarian literatur lebih luas (MTOR, Cakiroglu, Michels sudah dibaca); angka paper selalu dengan lokasi arXiv v4 (bukan prosiding).

## Aturan memperbarui konteks (penting)

Setiap kali ada informasi baru dari mahasiswa (hasil bimbingan, keputusan, perubahan rencana, hasil eksperimen):

1. Perbarui tabel **"Status terkini"** di file ini, termasuk tanggalnya.
2. Tambahkan entri di `docs/04_log_bimbingan.md`.
3. Perbarui bagian yang relevan di `docs/00_KONTEKS_DAN_PROGRES.md`. Tandai bagian yang direvisi, jangan hapus jejak keputusan lama.
4. Kalau ada riset atau dokumen baru yang panjang, buat file baru di `docs/` dengan nomor urut dan tanggal, lalu daftarkan di "Peta repo".
5. Commit dengan pesan berbahasa Indonesia yang menjelaskan apa yang berubah, misalnya `docs: catat hasil bimbingan 28 Nov`.

Jangan commit PDF paper (hak cipta), dataset video, atau file embedding besar. Simpan tautannya di `referensi/daftar_referensi.md`.

## Langkah berikutnya yang disarankan

1. Studi literatur metode berbasis vektor/embedding untuk Bab 1 (tugas dosen).
2. Konfirmasi ke dosen: arah projector (P3) dan varian P4, hipotesis H1–H3, dataset, grid CRF.
3. ~~Ekstraksi penuh, reproduksi apa adanya, dan protokol B0 bersih~~ (selesai 22 Nov, lihat `HASIL.md`). Split tetap: `eksperimen/restrav_reproduksi/split/comgenvid_split_v1.csv`. Berikutnya: re-encode seragam (codec, FPS, resolusi sama untuk semua kelas) untuk menetralkan perbedaan codec antar kelas, lalu jalankan `train_b0.py` lagi.
4. **Pilot H1 selesai (18 Des): tidak konklusif.** Berikutnya (menurut `docs/07` §9): pengulangan pada val+test gabungan dengan aturan yang sama (encode + ekstraksi val ±1.018 video per CRF, ±4 jam; perlu `--split` pada `jalankan_pilot_h1.py` dan penggabungan val+test pada `eval_h1.py`); keputusan akhir dari pengulangan, keduanya dilaporkan. Setelah itu bawa hasil ke bimbingan sebelum menetapkan CRF latih/cakupan inti.
5. ~~B0-CLS~~ (selesai 18 Des: 0,776 ± 0,003). ~~Michels dkk.~~ dibaca 18 Des. Berikutnya: pencarian literatur lebih luas sebelum paragraf kebaruan.
6. ~~6 pertanyaan~~ dijawab 18 Des (lihat tabel status). Sisa: tanggal seminar pasti, aturan AI prodi, gaya sitasi, status penguji (apakah juga pembimbing), hasil bimbingan.
7. **Probe DecepTIV selesai (19 Des): G1 gagal, G3 gagal, G2 terpenuhi.** Berikutnya (semua butuh keputusan mahasiswa/dosen dan pra-registrasi baru): (a) bawa ke bimbingan: H1 tidak konklusif, satu frame ≈ 0,99 di ComGenVid dan 0,89 di DecepTIV, ReStraV 0,69 lintas-generator; (b) mahasiswa mengirim permintaan akses CoCoVideo (dataset berpasangan, tanpa generator 8 fps); (c) bila dilanjutkan di DecepTIV: re-encode seragam sebelum membandingkan M1/M2/M3, atau analisis dalam-generator.
8. **Re-encode seragam selesai (19 Des): G3′ gagal, fusi gagal.** Berikutnya (butuh keputusan mahasiswa/dosen dan pra-registrasi baru): (a) bawa ke bimbingan minggu depan: bingkai evaluasi terkontrol (audit jalan pintas + ketahanan kompresi), hasil H1 tidak konklusif, satu frame kuat di dua dataset, ReStraV tahan CRF 35; (b) mahasiswa mengirim permintaan akses CoCoVideo (konfirmasi pada dataset berpasangan lain); (c) pilihan eksperimen berikut (butuh pra-registrasi baru + izin): latih pada fitur CRF 0 dan uji pada fitur CRF 35 (tanpa encode/ekstraksi/unduhan baru, hitungan menit; menjawab pertanyaan gaya H1 di DecepTIV), H1 penuh di DecepTIV pada data seragam (butuh unduhan tambahan), atau analisis dalam-generator.
