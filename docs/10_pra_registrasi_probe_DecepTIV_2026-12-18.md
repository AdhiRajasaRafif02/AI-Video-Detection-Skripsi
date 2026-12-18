# 10 — Pra-registrasi probe tahap 1 pada DecepTIV (18 Des 2026)

Ditulis dan di-commit SEBELUM fitur DecepTIV diekstrak dan sebelum satu pun hasil model dilihat. Status keseluruhan: **usulan asisten, belum disetujui dosen** (dataset baru belum dibicarakan di bimbingan).

## 1. Alasan
Uji kandidat (`docs/09` §6, `HASIL.md` Run 6) menunjukkan pada ComGenVid tampilan satu frame saja memisahkan kelas ≈ 0,99, sehingga metode apa pun tidak bisa dibuktikan membaca gerakan. Perlu dataset yang isi real dan AI-nya dicocokkan. Dokumen ini hanya mendaftarkan **probe murah (go/no-go)** pada subset DecepTIV, bukan eksperimen akhir.

## 2. Fakta tentang DecepTIV (diverifikasi 18 Des 2026; halaman = PDF arXiv 2612.22041v1)
- Video AI dibuat dari keterangan (caption) dan, untuk I2V, dari frame klip asli yang sama (hlm. 4–5, Gambar 3). Tanpa pencocokan isi, AUC turun ≈ 30% (Tabel VI, hlm. 12).
- Real: ±3.000 klip YouTube-8M, tiga kategori (Firefighter 813, Weather 1.100, Soldier 1.087; hlm. 4). Split resmi train 2.183 / val 397 / test 420 per generator (Tabel II, hlm. 3). Real di-encode ulang libx264 CRF 22 (hlm. 4; Tabel IX, hlm. 14).
- Generator memakai pengaturan encode berbeda (Tabel IX): HunyuanVideo H.264 CRF 23, 624×832, 24 fps; Open-Sora MPEG-4 Part 2 / H.264 1024 kbps, 848×480, 24 fps; Veo3 H.264 bawaan penyedia, 1280×720, 24 fps; Sora2 720×1280 30 fps; DynamiCrafter, SVD, CogVideo 8 fps (tidak dipakai di sini karena FPS < 11,5).
- Lisensi CC BY-NC 4.0 (kartu dataset Hugging Face `sotossta/DecepTIV`). Dapat diunduh tanpa login (diperiksa 18 Des).
- **Pada generator yang sama, detektor satu frame sudah 0,96–0,99 AUC (Tabel VI)** walau isi dicocokkan. Penurunan AUC akibat kompresi CRF 23 di Tabel VII (hlm. 14) adalah untuk detektor lain (Xception, F3Net, FTCN, DeMamba, TuneTIV), **bukan ReStraV**.
- Belum diketahui / belum diverifikasi: apakah ReStraV bekerja di data ini; apakah klip dari satu video YouTube tersebar lintas split (nama berkas hanya nomor; lihat §7); isi ReStraV pada Sora2 potret.

## 3. Subset dan unduhan
Zip diunduh dari Hugging Face ke `D:\Skripsi\data\deceptiv\zip\` (4 berkas, ±24,7 GB): Real, HunyuanVideo, Open-Sora, Veo3-T2V. Hanya `videos/` dan `splits/` diekstrak (`persiapan_data/ekstrak_zip_deceptiv.py`); `videos_pert/` dilewati. Generator berFPS 8 dan generator komersial lain tidak diunduh pada tahap ini.

## 4. Aturan data (ditetapkan sekarang)
1. **Pasangan** = (kategori, nomor). Nomor sama = isi sama pada Real dan semua generator.
2. **Split** memakai berkas `splits/*.txt` resmi, tidak diubah. (Daftar identik antar generator diperiksa lokal setelah ekstraksi.)
3. **Pengecualian tingkat pasangan:** pasangan dibuang bila video mana pun di dalamnya (Real, Hunyuan, Open-Sora; Veo3 untuk pasangan test) berdurasi < 2,0 s, FPS < 11,5, atau gagal dibaca. (Aturan sama dengan split v2 ComGenVid; sebab: jendela ReStraV 24 frame/2 s.)
4. **Subsampling hanya untuk menekan biaya:** train = 800 pasangan acak (seed 20261218) dari yang lolos; val dan test = semua. Tiap pasangan train/val = Real + SATU generator palsu (Hunyuan atau Open-Sora, dipilih acak seed yang sama); tiap pasangan test = Real + Hunyuan + Open-Sora + Veo3-T2V. Label 1 = real, 0 = palsu.
5. **Pra-pemrosesan frame (menyimpang dari upstream, disengaja):** center-crop persegi (sisi terpendek) lalu resize 224×224 bikubik. Kode upstream meremas frame (squash) ke 224×224 (`restrav_lokal.py:95`); rasio gambar berbeda antar kelas (Hunyuan potret 3:4, Veo3 dan real umumnya lanskap) akan menjadi distorsi berbeda = jalan pintas rasio gambar. Konsekuensi: "B0" di DecepTIV bukan reproduksi persis upstream. Metadata rasio gambar direkam untuk probe M0.
6. Jendela 24 frame, 2 detik, pusat di tengah video, aturan sampling `restrav_lokal.decode_clip` (tidak berubah).
7. Manifes tetap `eksperimen/restrav_reproduksi/split/deceptiv_manifest_v1.csv` dibuat oleh `buat_manifest_deceptiv.py` dari metadata, **di-commit sebelum ekstraksi fitur**.

## 5. Metode dan protokol (latih: Real vs {Hunyuan, Open-Sora}; semua pemilihan hanya dari val)
| Kode | Isi |
|---|---|
| M0 metadata | gradient boosting (`HistGradientBoostingClassifier`, random_state 0) pada fps, lebar, tinggi, aspek, durasi, log(bitrate), jml_frame |
| M1 satu-frame | regresi logistik pada CLS frame ke-12 (tengah), terstandardisasi dari train; C ∈ {0,001; 0,01; 0,1; 1} dipilih dari AUROC val |
| M2 B0 | 21 fitur ReStraV (CLS+patch), MLP 21-64-32-1, protokol `train_b0.py` (normalisasi dari train, bobot kelas, 10 epoch), 5 seed, skor dirata-rata |
| M3 B0-acak | sama dengan M2, tetapi urutan 24 frame diacak (permutasi per video, seed = crc32(path) xor 20261218) untuk latih dan uji |
| M4 B0-CLS | 21 fitur dari CLS saja |
| M5 B0-CLS-acak | idem, urutan diacak (permutasi sama) |
Skor evaluasi = 1 − P(real) (kelas positif = AI). **Test:** dalam-generator (Real vs Hunyuan, vs Open-Sora, gabungan) dan **lintas-generator (Real vs Veo3-T2V)**. AUROC dengan CI95 bootstrap berpasangan atas `pair_id` (2.000 resampel, seed 12345). Selisih berpasangan: M2−M1, M2−M3, M4−M5, M2−M4.

## 6. Aturan membaca hasil (go/no-go, ditetapkan sebelum hasil; ambang 0,70 adalah pilihan saya, bukan dari literatur)
- **G1 (ReStraV bekerja lintas generator):** AUROC M2 pada lintas-Veo3 ≥ 0,70 **dan** batas bawah CI > 0,5.
- **G2 (urutan penting):** M2 − M3 pada lintas-Veo3, batas bawah CI > 0.
- **G3 (melampaui tampilan):** M2 − M1 pada lintas-Veo3, batas bawah CI > 0. Berlaku sama untuk metode baru mana pun nanti.
- **G4 (peringatan jalan pintas):** M0 ≥ 0,90 pada dalam-gabungan = ada jalan pintas metadata. Ini tidak mendiskualifikasi sendiri, tetapi mewajibkan semua evaluasi lanjutan lewat re-encode seragam.

Keputusan:
- **G1 dan G2 terpenuhi:** lanjut ke H1 pada DecepTIV (re-encode CRF 0/10/20/30/40 pada test) dan ekstraksi generator lain; **minta izin mahasiswa dulu**.
- **G1 terpenuhi, G2 tidak:** ReStraV bekerja, tetapi bukan lewat urutan frame; klaim "lintasan" tidak boleh dipakai di data ini; studi kompresi tetap sah sebagai ketahanan detektor; bawa ke dosen.
- **G1 tidak terpenuhi:** ReStraV di lantai lintas-generator pada data ini; analisis kompresi dibatasi dalam-generator, atau cari dataset lain (CoCoVideo, perlu persetujuan akses dari penulis).
- **G3 tidak terpenuhi (satu frame ≥ B0):** dilaporkan apa adanya; metode baru hanya sah dinamai solusi bila lolos G3.
Tidak ada percobaan tambahan setelah melihat hasil; langkah lanjutan butuh pra-registrasi baru.

## 7. Risiko dan audit yang diketahui sebelum hasil
- **Kebocoran antar split:** nomor klip berurutan sering berasal dari satu video YouTube (keterangan klip 0000 dan 0001 Firefighter menyebut kejadian yang sama; prompt dari repo GitHub). Pada split resmi, hanya 14–16% pasangan nomor berurutan jatuh di split berbeda (acak murni ≈ 56%), jadi split resmi tampak sudah berkelompok; sisa kemungkinan bocor di batas split **belum bisa dipastikan**. Audit deskriptif: kemiripan kosinus CLS frame pertama antar klip berurutan yang menyeberang batas split dibandingkan yang tidak.
- Sora2 potret tidak ikut tahap ini; masalah rasio ditangani dengan crop persegi (§4.5).
- Generator latih hanya Hunyuan dan Open-Sora (kualitas lebih rendah dari Veo3); lintas-generator bisa rendah. Itu hasil yang sah.
- Tiga topik saja (Firefighter, Soldier, Weather): klaim terbatas pada tiga jenis adegan itu.
- Biaya: ±4.070 video × ±1,2 s ≈ 1,4 jam ekstraksi (perkiraan dari ComGenVid; akan diukur). Metadata dan manifes ±menit.

## 8. Hasil probe tahap 1 (dijalankan 18–19 Des 2026, setelah manifes `b8c6fcb` dan skrip `39cee28` di-commit)

Fitur: 4.066 video, 0 gagal, tanpa NaN (`D:\Skripsi\data\fitur\deceptiv_probe.h5`). Keluaran lengkap: `D:\Skripsi\data\hasil\deceptiv_probe\` (`auroc.csv`, `selisih.csv`). Bootstrap atas `pair_id`, 2.000 resampel. Tidak ada aturan yang diubah.

| Metode | Dalam-Hunyuan | Dalam-Open-Sora | Dalam-gabungan | **Lintas-Veo3** [CI95] |
|---|---|---|---|---|
| M0 metadata teknis | 1,000 | 1,000 | 1,000 | 0,995 [0,987; 1,000] |
| M1 satu frame (CLS) | 0,941 | 0,918 | 0,930 | 0,888 [0,867; 0,909] |
| **M2 B0 (21 fitur)** | 0,891 | 0,786 | 0,838 | **0,687 [0,650; 0,721]** |
| M3 B0, urutan diacak | 0,717 | 0,629 | 0,673 | 0,596 [0,560; 0,632] |
| M4 B0-CLS | 0,818 | 0,712 | 0,765 | 0,673 [0,636; 0,709] |
| M5 B0-CLS, urutan diacak | 0,728 | 0,621 | 0,675 | 0,607 [0,570; 0,644] |

Rata-rata lima seed M2 lintas-Veo3: 0,683 ± 0,007 (semua seed di bawah 0,70).

Selisih berpasangan (lintas-Veo3): M2 − M3 = +0,091 [+0,051; +0,130]; M2 − M1 = −0,202 [−0,244; −0,160]; M4 − M5 = +0,067 [+0,030; +0,105]; M2 − M4 = +0,013 [−0,015; +0,042].

**Pembacaan menurut §6 (apa adanya):**
- **G1: GAGAL.** AUROC M2 lintas-Veo3 = 0,687 < 0,70 (CI atas 0,721 dicatat deskriptif; aturan menguji titik estimasi). Cabang: "G1 tidak terpenuhi".
- **G2: terpenuhi.** M2 − M3 > 0 pada lintas-Veo3 (batas bawah +0,051). Pemeriksaan: M3 dan M5 dilatih dan diuji pada fitur yang diacak (`uji_probe_deceptiv.py` baris 147), bukan sekadar diuji pada data acak, sehingga selisihnya bukan efek pergeseran distribusi.
- **G3: GAGAL jelas.** Satu frame (0,888) mengungguli B0 (0,687) sekitar 0,20 pada lintas-Veo3.
- **G4: TERPICU.** M0 = 1,000 pada dalam-gabungan dan 0,995 pada lintas-Veo3: metadata teknis saja memisahkan kelas, jadi semua evaluasi lanjutan wajib lewat re-encode seragam.

**Arti (fakta terukur):** ReStraV generalisasi lemah ke generator yang belum dilihat (0,69); tampilan satu frame jauh lebih kuat; berbeda dengan ComGenVid, urutan frame di sini membawa sinyal (G2), yaitu ada sinyal temporal nyata tetapi lebih kecil daripada sinyal tampilan; metadata berkas saja sudah memisahkan kelas.

**Keputusan menurut §6:** G1 tidak terpenuhi → tidak mengunduh generator lain dan tidak menjalankan H1 pada DecepTIV sekarang. Pilihannya (analisis dalam-generator, atau CoCoVideo) membutuhkan pra-registrasi baru dan keputusan mahasiswa/dosen. Tidak ada percobaan tambahan di atas probe ini.

**Batasan (tidak mengubah vonis apa pun):**
1. M1 dijalankan pada berkas mentah yang metadatanya memisahkan kelas sempurna (G4). Center-crop tidak menghapus artefak codec/resolusi di piksel, sehingga sebagian 0,888 mungkin jalan pintas yang sama; selisih G3 bisa terlalu besar. Alasan untuk membandingkan M1, M2, M3 setelah re-encode seragam pada pra-registrasi berikutnya. Bukan alasan memaafkan kegagalan G3.
2. M2 memakai crop persegi, bukan kode asli ReStraV (squash 224×224); bukan reproduksi persis.
3. Latih hanya 2 generator (800 pasangan); uji lintas hanya satu generator (Veo3-T2V, 418 pasangan); tiga topik; dataset baru (paper v1, belum direplikasi).
4. **Audit kebocoran antar split (deskriptif, bukan gerbang pra-registrasi; `audit_bocor_deceptiv.py`):** kemiripan kosinus CLS frame pertama pada klip Real bernomor berurutan: satu split rata-rata 0,557 (n = 837); melewati batas split 0,213 (n = 184); pasangan acak satu kategori 0,214. Tetangga terdekat Real test di train/val: rata-rata 0,611 (pembanding dalam train 0,631); 0 dari 418 di atas 0,95. Tidak tampak kebocoran; split resmi tampak sudah berkelompok per video sumber.
