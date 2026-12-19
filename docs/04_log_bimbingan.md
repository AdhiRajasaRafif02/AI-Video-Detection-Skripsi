# Log Bimbingan dan Keputusan

Format setiap entri: tanggal, sumber, apa yang terjadi, status. Entri terbaru di atas. "Arahan dosen" = yang diceritakan mahasiswa, bukan notulen langsung.

---

## 18 Desember 2026 — Sesi Claude Code: aturan kerja dan telaah kesiapan seminar

- **Keputusan mahasiswa:** model kerja = Sonnet high, dengan advisor (Opus) dikonsultasikan di setiap prompt (dicatat di CLAUDE.md aturan 7). Tabel model/effort lama digantikan.
- Mahasiswa menyatakan **belum ada perkembangan sejak 22 Nov** (tidak ada bimbingan baru yang dilaporkan, tidak ada persetujuan dosen). Rencana: menulis Bab 1–3 di chat lain, dan brainstorming kesiapan seminar proposal di sini, dengan telaah yang kritis seperti dosen/penguji.
- Dibuat `docs/06_kesiapan_seminar_proposal_2026-12-18.md` (draf): lubang desain B1–B10, inkonsistensi dokumen, komponen seminar, 6 pertanyaan terbuka. **Usulan asisten, belum didiskusikan dengan dosen.**
- Catatan: angka paper ReStraV Tabel 1 (MLP, VidProM): akurasi 94,17%, AUROC 98,63%; abstrak pada teks yang sama menulis akurasi 97,17% (tidak cocok, perlu dicek di PDF).
- **Jawaban mahasiswa atas 6 pertanyaan (docs/06 E):** (1) tanggal seminar belum diberi tahu, kemungkinan akhir tahun/awal Januari, jadi secepat mungkin; (2) panduan prodi ada (zip `Seminar_proposal_rafif`: pedoman UI 2025, template TA, contoh proposal Teknik Komputer FTUI); (3) bimbingan berikutnya rencananya hari ini, paling lambat minggu depan; (4) penguji menurut mahasiswa hanya Dr. Eng. Mia Rizkinia, S.T., M.T.; (5) dataset dari ComGenVid, terbuka menambah kalau masuk akal; Sora ber-watermark boleh dipakai atau diabaikan; klip MSVD bermasalah ditanyakan; (6) hanya GTX 1650 4 GB, bersedia sewa GPU moderat bila perlu.
- **Hasil nyata (18 Des):** B0 pada split v2 (7 klip MSVD dikeluarkan) AUROC 0,8351 ± 0,0027; B0-CLS 0,7760 ± 0,0034; probe metadata AUROC 1,000; B0 0,81–0,87 pada subset FPS/resolusi dicocokkan; semua 7 klip yang dikeluarkan memang punya frame kembar, sisa 5 klip kembar hanya di train. Rincian: `eksperimen/restrav_reproduksi/HASIL.md` Run 3–4.
- **Pipeline re-encode diuji:** tanpa `-copyts` klip MSVD ber-`start_time` ≠ 0 bergeser; dengan `-copyts` 10/12 identik di CRF 0. CRF 0 dijalankan di seluruh test sebagai kontrol.
- **Pra-registrasi pilot H1** ditulis sebelum hasil kompresi: `docs/07` (aturan keputusan, perubahan, rencana cadangan per hasil). **Pilot dimulai 18 Des ±10.48**, urutan CRF 0, 40, 20, 30, 10, split test; hasil belum ada saat entri ini ditulis.
- **Dibaca dari teks (alphaXiv):** Cakiroglu dkk. (2606.31004v2), MTOR (2610.06378v1), ReStraV v4 (2507.00583v4). Michels dkk. (arXiv 2607.00948v2) ditemukan lewat daftar pustaka Cakiroglu dan dibaca. **Temuan nyata:** mean curvature real 100,05° > AI 94,14° di source (berlawanan dengan premis paper; `docs/07` Perubahan 5). Probe fitur tunggal: terbaik 0,712 (tidak ada jalan pintas satu fitur). Angka paper difinalkan di `docs/08` §5.
- **Peringatan kepatuhan AI (pedoman UI 2025):** prosa Bab 1–3 harus ditulis mahasiswa sendiri; dilarang mengunggah manuskrip belum terbit ke platform AI berbobot tertutup; wajib pernyataan penggunaan AI (CLAUDE.md aturan 9, `docs/08` §10). Aturan prodi Teknik Komputer FTUI belum diketahui; perlu ditanyakan.
- **Klarifikasi mahasiswa (18 Des, sore):** pembimbing sendiri yang meminta/mengizinkan bantuan AI dan aturan terbaru Teknik Komputer FTUI dari dosen tidak membatasinya; syaratnya mahasiswa memahami isinya. Dicatat di CLAUDE.md aturan 9 (status: pernyataan mahasiswa). Commit dilakukan sebelum H1 selesai atas permintaan mahasiswa; commit berikutnya setelah hasil H1.
- Dibuat `docs/08` (jawaban telaah, cakupan inti, desain projector, bahan bimbingan). **Semua usulan di dalamnya belum disetujui dosen.**

---

## 22 November 2026 — Sesi Claude Code: setup ReStraV dan dataset

- **Keputusan mahasiswa:** mulai eksperimen baseline (real vs AI, tanpa projector, tanpa kompresi tambahan) sambil menunggu persetujuan projector.
- Dataset ComGenVid dicek: 5.100 video (MSVD/Sora/VEO3 masing-masing 1.700), 28,18 GB video; `embeddings.parquet` berisi DINOv3 (tidak dipakai). Diunduh ke `D:\Skripsi\data\comgenvid`.
- **Risiko kebocoran:** MSVD bitrate jauh lebih tinggi (±9 vs ±1,4 Mbps Sora, perkiraan dari ukuran/durasi), FPS MSVD bervariasi sedangkan Sora 30 dan VEO3 24, resolusi VEO3 seragam 1280×720, 29 video Sora ber-watermark. Hasil pada video asli harus dibaca dengan catatan ini.
- Kode ReStraV resmi (commit `c51ee52`) disalin dan disesuaikan (`eksperimen/restrav_reproduksi/PERUBAHAN.md`).
- **Temuan:** kode resmi memakai CLS+patch = 257×384 = 98.688-D pada 224×224, sedangkan teks paper (Bag. 4) menulis 75.648-D dan bertentangan sendiri (224×224 dengan ViT-S/14 menghasilkan 256 patch, bukan 196). Reproduksi mengikuti kode. `train.py` resmi menormalisasi sebelum split.
- **Hasil nyata pertama (Run 1):** ekstraksi 5.100/5.100 video berhasil (1 jam 42 menit). Reproduksi `train.py` apa adanya: AUROC 0,834, accuracy 0,758 (test 1.700 video, satu seed). Protokol belum bersih, jadi belum menjadi B0 final. Rincian di `eksperimen/restrav_reproduksi/HASIL.md`.
- **B0 protokol bersih (Run 2):** split tetap berkelompok per YouTube ID (MSVD: 1.306 video sumber untuk 1.700 klip), normalisasi dari train, bobot kelas, τ dari val, 5 seed. AUROC 0,834 ± 0,004. Pada split acak tanpa kelompok, AUROC 0,842 ± 0,002 (26,5% klip MSVD test punya saudara di train). **Usulan asisten, belum dikonfirmasi dosen:** protokol ini dipakai untuk semua CRF, dengan AUROC sebagai metrik utama.

---

## 21 November 2026 — Sesi Claude Code: draf studi literatur Bab 1

Dibuat `docs/05_studi_literatur_bab1_2026-11-21.md` untuk tugas dosen. Referensi baru terverifikasi eksistensinya (DINOv2, Cozzolino, D3, dsb.). Isi paper selain ReStraV baru dari ringkasan alphaXiv, **belum dibaca di PDF**. Interpretasi "berbasis vektor" belum dikonfirmasi dosen.

---

## 21 November 2026 — Bimbingan (hasil dilaporkan mahasiswa)

**Masukan dosen tentang projector:**
1. Kenapa dinamakan projector padahal neuron biasa?
2. Bentuknya berapa node?
3. Bagaimana efek sebelum dan sesudahnya?
4. Apakah works kalau tanpa contrastive loss?
5. Apakah ini contrastive learning?
6. Referensi apa yang dipakai untuk matematisnya?

**Tugas dari dosen:** membuat studi literatur metode-metode berbasis vektor dengan referensi jelas, untuk mulai menulis Bab 1. **Status: belum dikerjakan** (ditunda, mahasiswa memprioritaskan memahami projector).

**Tindak lanjut:** riset lengkap di `docs/02_riset_projector_2026-11-21.md`. Revisi desain yang diusulkan: projector tanpa bias, 384→384 dengan inisialisasi identitas, konsistensi pada fitur terstandardisasi, tambah model P4 (contrastive) sebagai ablasi. **Status: usulan, belum disetujui dosen.**

**Permintaan mahasiswa:** setiap argumen harus punya lokasi di referensi dan tanpa celah logika.

---

## 13 November 2026 — Persiapan bimbingan (sesi Claude)

- Mahasiswa melaporkan kritik dosen sebelumnya: menganalisis ReStraV + DINOv2 pada video terkompresi "hanya eksperimen, bukan membuat sesuatu". Dosen juga bertanya "hipotesisnya apa".
- Yang pasti menurut mahasiswa: (1) eksperimen ReStraV + DINOv2 pada video terkompresi, (2) peningkatan metode lalu eksperimen ulang.
- Disusun: projector konsisten-kompresi sebelum geometri, hipotesis H1–H3, model B0/B1/P1/P2/P3. Lihat `docs/01_ringkasan_bimbingan_2026-11-13.md`.

---

## 29 Oktober 2026 — "Studi Literatur 5" (ChatGPT)

- Fokus dipersempit: ReStraV vs MISLnet → ReStraV saja.
- Kritik dosen: ReStraV memang sudah memakai DINOv2, jadi pasangan itu bukan kontribusi baru. Pilihan yang dibahas: solusi degradasi kompresi atau perbandingan encoder.
- Usulan saat itu: paired geometry consistency (adapter setelah 21 fitur). Direvisi 13 Nov.

---

## Sebelumnya (Juli – Oktober 2026)

Lihat tabel kronologi di `docs/00_KONTEKS_DAN_PROGRES.md` Bagian 4. Ringkasnya: eksplorasi topik (Juli) → fokus video AI terkompresi (Agustus) → ReStraV sebagai landasan (3 Sep) → arahan dosen: metode ringan, 2–3 paper 10 tahun terakhir termasuk review (24 Sep) → arah analisis + perbaikan, real dan AI dikompresi setara (1 Okt) → ReStraV vs MISLnet (8 Okt).


## 18 Desember 2026 (malam) — Hasil pilot H1

- Pilot selesai 14.56 (5 CRF × 1.019 video test; encode dan ekstraksi tanpa kegagalan). `eval_h1.py` dijalankan sekali; aturan `docs/07` diterapkan tanpa perubahan.
- **Hasil: TIDAK KONKLUSIF.** Δ AUROC(CRF 40) = −0,039 [−0,0585; −0,0202], δ = 0,03. AUROC datar sampai CRF 30, turun hanya di CRF 40 (0,8376 → 0,7985). Detail di HASIL.md Run 5 dan docs/07 §10.
- Langkah berikutnya menurut docs/07 §9: pengulangan pada val+test gabungan. Belum dijalankan; menunggu keputusan mahasiswa soal waktu komputasi (±4 jam).
- Bahan bimbingan: hasil ini mengubah argumen projector (penurunan baru jelas di CRF yang sangat berat, bitrate 0,11–0,24 Mbps); perlu didiskusikan dengan dosen apakah CRF 40 realistis sebagai skenario.


## 18 Desember 2026 (malam) — Uji kandidat pembaca lintasan
- Menanggapi permintaan "solusi bila hasil jelek": diuji empat model pembaca lintasan CLS (selisih orde-1/2; ide dari MOTSR dan V-PVP) dengan aturan yang dikunci lebih dulu (`docs/09`).
- Hasil: AUROC 0,9948 pada test, tetapi baseline hanya-tampilan (Z0) juga 0,9948 → klaim dicabut. ComGenVid dapat dipisahkan oleh statistik tampilan CLS (≈ 0,995); uji pasca-hoc eksploratif: satu frame saja 0,990–0,991 (regresi logistik) dan hampir tidak terganggu kompresi. Implikasi besar untuk desain evaluasi (perlu dataset dengan isi dicocokkan atau kontrol tampilan) — bahan bimbingan.


## 19 Desember 2026 (dini hari) — Probe tahap 1 DecepTIV
- Mahasiswa menyetujui unduhan subset kecil DecepTIV (±25 GB; usulan asisten, belum disetujui dosen). Diunduh Real, HunyuanVideo, Open-Sora, Veo3-T2V ke `D:\Skripsi\data\deceptiv`; unduhan sempat terputus (wifi, laptop tidur; log lama salah menulis "selesai" karena bug kode status), dilanjutkan dengan resume tanpa data hilang.
- Aturan (docs/10) dan manifes (`b8c6fcb`) di-commit sebelum fitur. Ekstraksi 4.066 video: 0 gagal.
- **Hasil:** lintas-Veo3 AUROC metadata 0,995; satu frame 0,888; B0 0,687 [0,650; 0,721]; B0 acak 0,596. G1 gagal, G2 terpenuhi, G3 gagal, G4 terpicu. Audit kebocoran split bersih. Detail: `docs/10` §8, `HASIL.md` Run 7.
- Keputusan menurut aturan terkunci: tidak mengunduh sisa dataset dan tidak menjalankan H1 di DecepTIV. Menunggu keputusan mahasiswa/dosen (CoCoVideo atau analisis dalam-generator, dengan pra-registrasi baru).

## 19 Desember 2026 (pagi) — Re-encode seragam DecepTIV (docs/11)
- Mahasiswa menyetujui eksperimen re-encode seragam (balasan atas rekomendasi: gunakan dataset yang ada dulu; CoCoVideo menyusul setelah seminar proposal; bimbingan minggu depan). Mahasiswa juga menanyakan dataset buatan sendiri: rekomendasi asisten belum sekarang (tidak menyelesaikan kekuatan satu frame; waktu mepet), hanya tambahan kecil nanti.
- Aturan (docs/11) dan skrip di-commit sebelum encode (`3a6e58e`). 4.066 video × CRF 0/35 diproses, 0 gagal (±1,5 jam encode+ekstraksi per kondisi).
- **Hasil:** metadata 0,995 → 0,656 lintas-Veo3 (jalan pintas wadah netral); satu frame 0,882 / 0,852 (tidak turun setelah wadah disamakan); B0 0,714 / 0,745; G3′ gagal; fusi (Q4) gagal; B0 tahan CRF 35 (dilatih dan diuji pada kondisi sama; transfer latih-bersih → uji-terkompresi belum diuji), satu frame turun 0,03–0,04. Detail `docs/11` §8, `HASIL.md` Run 8.
- Keputusan menurut aturan terkunci: skripsi dibingkai ulang sebagai evaluasi terkontrol; dibawa ke bimbingan minggu depan. Tidak ada percobaan tambahan tanpa pra-registrasi baru dan izin mahasiswa. Dataset DecepTIV tetap usulan, belum disetujui dosen.

## 19 Desember 2026 (siang) — Uji transfer latih CRF 0 → uji CRF 35 (docs/12)
- Mahasiswa menyetujui ("Ya, jalankan"). Aturan dan skrip di-commit sebelum hasil (`0d6f034`); satu kali jalan.
- **Hasil:** dalam-gabungan B0 −0,090 [−0,118; −0,061] (turun jelas), satu frame −0,047 (turun jelas), fusi −0,049; lintas-Veo3 semua tidak konklusif. Satu frame tetap jauh di atas B0 (−0,161); sinyal urutan frame bertahan (+0,085). Tidak bisa dibandingkan langsung dengan ComGenVid (CRF, resolusi, sumber, dataset berbeda); "B0 tahan CRF 35" hanya berlaku bila dilatih pada video terkompresi. Deskriptif: latih pada CRF 35 memulihkan sebagian besar penurunan B0, hipotesis B1 belum diuji terdaftar. Detail `docs/12` §6, `HASIL.md` Run 9.

## 19 Desember 2026 (sore) — Literatur solusi kompresi (docs/13)
- Mahasiswa menegaskan arah: metode untuk mendeteksi video AI dan video AI terkompresi, dengan solusi bila hasil kurang, harus ada referensi paper dan belum pernah dilakukan. Asisten mencari dan membaca karya terdekat (DCPT, VINA, CAFRL, RPG, Punctum, RA-Bench); celah tercatat sebagai "dalam pencarian ini tidak ditemukan", bukan klaim pertama. Usulan arah dan peringatan (ruang perbaikan kecil pada satu frame di CRF 35) di `docs/13`; belum disetujui.

## 19 Desember 2026 (siang) — Uji konsistensi berpasangan (docs/14)
- Mahasiswa menyetujui jalan (dataset lain boleh menyusul; seminar proposal membahas rencana, bukan hasil). Aturan di-commit sebelum encode CRF 45. Hasil: melatih ReStraV dengan salinan terkompresi memulihkan ≈ +0,12 AUROC di CRF 45 (dalam-gabungan 0,631 → 0,751), tetapi hampir semuanya dari augmentasi-saja; suku konsistensi hanya +0,0045. ReStraV tetap jauh di bawah satu frame (0,751 vs 0,851). Status kandidat; belum dibahas dengan dosen.

## 19 Desember 2026 (sore) — Bahan bimbingan diperbarui
- `docs/08` §12 menggantikan §11 (usang): hasil terukur sampai docs/14, lima keputusan untuk dosen (ReStraV tetap utama atau tidak, bingkai solusi, dataset, grid CRF, aturan AI/judul), dan peringatan penguji. Bimbingan berikutnya: minggu depan.

## 19 Desember 2026 (sore) — Pilihan berbasis codec dibaca (docs/13 §7)
- Tiga paper (CoDe 2611.22996, VAE Rhythm 2611.21114, Phantom 2612.06432) dibaca. Hanya VAE Rhythm yang layak diuji kelayakannya sebagai pendamping; belum ada eksperimen. Temuan sampingan: ReStraV lemah di benchmark lain (50–52 AUROC di AIGVDBench pada VAE Rhythm Tabel 2).

## 19 Desember 2026 (malam) — Ringkasan untuk brainstorming dengan ChatGPT (docs/15)
- Mahasiswa meminta brainstorming dengan ChatGPT Plus miliknya; dipilih Cara A (mahasiswa menyalin ringkasan dan jawaban). Ringkasan tanpa nama/kampus, memuat angka hasil sendiri; disarankan Temporary Chat; catatan Pedoman UI §4.1 butir 8. Jawaban ChatGPT wajib diverifikasi (rujukan, kecocokan dengan docs/11–14) sebelum dipakai.

## 19 Desember 2026 (malam) — Jawaban ChatGPT diperiksa (docs/16)
- Mahasiswa membawa jawaban ChatGPT atas ringkasan docs/15. Diverifikasi dan dikritik di `docs/16`: rujukan DecepTIV benar, ReStraV nyata (URL prosiding tidak dibuka); sebagian besar usulan sudah ada di docs/11–14; 8 butir "belum diketahui" dijawab dari data; usulan murah baru (rata-rata 24 frame tanpa urutan, transfer Hunyuan↔Open-Sora) belum dijalankan dan butuh pra-registrasi + izin. Tidak ada eksperimen baru.

## 19 Desember 2026 (malam) — Putaran 2 brainstorming dengan ChatGPT (docs/17)
- Mahasiswa ingin Claude dan ChatGPT menuntaskan masalah bersama; eksperimen hasil brainstorming baru dijalankan setelah Claude yakin (tetap dengan aturan dikunci di muka). Pesan putaran 2 disiapkan di `docs/17`; jawabannya akan dibawa mahasiswa.

## 19 Desember 2026 (malam) — Paket kontrol A dan uji blok B (docs/18)
- Atas arahan mahasiswa ("sampai Claude pede, jalankan"), dijalankan dua paket dengan aturan dikunci di muka (docs/18): paket A (kontrol pada fitur tersimpan; reproduksi docs/14 lulus) dan paket B (konfirmatori pada blok klip yang belum dipakai, 294 pasangan uji). Hasil B: penurunan ReStraV (−0,204 di CRF 45), pemulihan oleh data terkompresi (+0,113), dan ReStraV tetap di bawah satu frame (−0,099) **terkonfirmasi** dalam protokol ini; konsistensi tidak menambah (+0,0014, melintasi nol); tidak ada kandidat lain yang terbukti; satu frame ikut turun (−0,07). Transfer antar-generator ReStraV lemah (paket A, deskriptif). Belum ada keputusan dosen; semua tetap usulan/eksploratif sampai bimbingan.

## 19 Desember 2026 (malam) — Ringkasan bimbingan diperbarui (docs/08 §13)
- Atas permintaan mahasiswa, ringkasan satu halaman untuk bimbingan minggu depan diperbarui dengan paket B sebagai bukti utama; §12 ditandai diperbarui, tidak dihapus. Enam pertanyaan untuk dosen, termasuk apakah augmentasi + evaluasi terkontrol memenuhi "membuat sesuatu". Belum ada keputusan dosen.
