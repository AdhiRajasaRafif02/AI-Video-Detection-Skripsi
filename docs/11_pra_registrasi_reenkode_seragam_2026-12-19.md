# Pra-registrasi: re-encode seragam pada subset DecepTIV (19 Des 2026, ditulis dan di-commit SEBELUM encode penuh, fitur, dan hasil)

Status: **usulan asisten, disetujui mahasiswa untuk dijalankan (pesan 19 Des: "Oke boleh"); belum dibahas dengan dosen.** Semua ambang di bawah adalah pilihan saya, bukan dari literatur.

## 1. Pertanyaan
Probe docs/10 (hasil `docs/10` §8) menemukan, pada lintas-Veo3: metadata 0,995, satu frame 0,888, ReStraV (B0) 0,687. Setiap kelas punya codec, FPS, resolusi, dan durasi berbeda. Pertanyaan: **jika semua kelas disamakan wadahnya, apakah (a) metadata dan satu frame tetap kuat, (b) B0 melampaui satu frame, (c) gabungan tampilan + fitur lintasan memberi tambahan, dan (d) bagaimana ketahanan terhadap H.264 CRF 35?**

## 2. Prosedur (`reenkode_seragam.py`), berlaku untuk SEMUA split (train/val/test) dan semua 4.066 video manifes `split/deceptiv_manifest_v1.csv`
- Jendela waktu: 2,5 s yang berpusat di tengah klip (`durasi/2`), sehingga jendela 2 s sampler ReStraV (berpusat di tengah klip, `restrav_lokal.decode_clip`) berisi frame yang sama dengan probe docs/10. Durasi minimum manifes 2,97 s.
- FPS 24 (Real 29,97 disamakan); tepat 60 frame per klip (terverifikasi pada 40 klip uji: semua 256×256, 2,5 s, 60 paket).
- Crop persegi tengah lalu skala bikubik ke **256×256** (≤ sisi pendek minimum Real = 272; tidak ada klip yang diperbesar).
- libx264 preset medium, GOP tetap 24, tanpa scene-cut, yuv420p, tanpa audio dan metadata, tag warna bt709/tv sama (warna semua sumber "unspecified"; tidak ada perbedaan tersembunyi).
- Dua kondisi, ditetapkan sekarang dan dua-duanya dilaporkan (tidak ada pemilihan): **CRF 0** (kontrol penyeragaman; hampir tanpa rugi) dan **CRF 35** (kompresi berat; di antara CRF 30 yang datar dan CRF 40 yang menurunkan B0 pada ComGenVid; pilihan saya).
- Ekstraksi fitur memakai `ekstrak_deceptiv.py` yang sama (crop persegi, 224×224, jendela 24 frame, satu lintasan menghasilkan fitur urutan asli dan acak, `SEED_ACAK` sama).

## 3. Metode (protokol docs/10 §5 tidak berubah; latih pada train hasil re-encode, C dan threshold dari val hasil re-encode)
M0′ metadata (praktis hanya bitrate dan sisa jumlah paket), M1′ satu frame, M2′ B0, M3′ B0-acak, M4′ B0-CLS, M5′ B0-CLS-acak, **tambahan baru: M6 fusi** = regresi logistik pada [CLS frame ke-12 + 21 fitur ReStraV] (kelas C sama dengan M1, dipilih dari val) dan **M7 fusi-acak** = idem dengan 21 fitur dari urutan diacak (kontrol: tambahan input tanpa informasi urutan). Bootstrap berpasangan atas `pair_id`, 2.000 resampel, seed 12345. Perbandingan antar kondisi memakai resampel yang sama (`bandingkan_kondisi.py`).

## 4. Aturan membaca hasil (ditetapkan sekarang)
- **Q1 metadata:** M0′ dalam-gabungan < 0,90 → jalan pintas metadata teknis netral; ≥ 0,90 → tersisa (hanya bitrate, yang pada CRF tetap mencerminkan kompleksitas konten; dilaporkan, tidak memblokir).
- **Q2 artefak pipeline pada satu frame:** ΔM1 = M1′ − M1 (mentah, docs/10) pada lintas-Veo3, selisih berpasangan. ΔM1 ≤ −0,05 dan CI atas < 0 → "sebagian besar kekuatan satu frame sebelumnya berasal dari perbedaan pipeline"; ΔM1 ≥ −0,03 dan CI bawah > −0,05 → "kekuatan satu frame berasal dari tampilan generator, bukan perbedaan wadah"; selain itu "tidak konklusif".
- **Q3 gerbang G1′–G3′:** definisi sama dengan docs/10 §6, pada fitur re-encode, dilaporkan per kondisi. G3′ terpenuhi = M2′ − M1′ pada lintas-Veo3 punya batas bawah CI > 0.
- **Q4 fusi (satu-satunya kandidat "solusi" yang didaftarkan):** terpenuhi bila pada lintas-Veo3, di **kedua kondisi**, M6 − M1′ punya batas bawah CI > 0 **dan** M6 − M7 punya batas bawah CI > 0. Dua-duanya perlu: yang pertama menunjukkan fitur lintasan menambah di luar tampilan, yang kedua menunjukkan tambahan itu berasal dari urutan frame, bukan sekadar tambahan input.
- **Q5 ketahanan kompresi:** Δ = AUROC(CRF 35) − AUROC(CRF 0) untuk M1′, M2′, M6 pada lintas-Veo3 dan dalam-gabungan. "Tahan" bila batas bawah CI > −0,03 (δ yang sama dengan docs/07).

Peta keputusan:
- G3′ terpenuhi di kedua kondisi → ReStraV melampaui tampilan setelah wadah disamakan; berikutnya pra-registrasi baru untuk H1 penuh di DecepTIV (butuh izin mahasiswa, unduhan tambahan).
- G3′ gagal dan Q4 terpenuhi → fusi menjadi kandidat solusi; **belum boleh diklaim** sampai dikonfirmasi pada generator/dataset lain (pra-registrasi baru; CoCoVideo).
- G3′ gagal dan Q4 gagal → tidak ada metode berbasis lintasan yang terbukti pada data ini; skripsi dibingkai ulang sebagai evaluasi terkontrol (audit jalan pintas, ketahanan kompresi) dan dibawa ke dosen.
- Tidak ada percobaan tambahan setelah melihat hasil; langkah lanjutan butuh pra-registrasi baru.

## 5. Batasan yang diketahui sebelum hasil
1. Re-encode tidak menghapus jejak kompresi lama di piksel (Open-Sora: 746 klip MPEG-4, 265 H.264; Real: sudah di-CRF 22 oleh pembuat dataset); hanya wadah, FPS, resolusi, dan durasi yang disamakan. Klaimnya terbatas pada itu, bukan "jejak codec hilang".
2. Skala asal berbeda per kelas (Real 720, Hunyuan 624, Open-Sora 480, Veo3 720 → 256); perbedaan penajaman akibat resampling bisa tersisa.
3. Resolusi 256 membuang detail halus; hasil tidak berlaku untuk resolusi lebih tinggi.
4. Latih hanya 2 generator, uji lintas hanya Veo3-T2V, tiga topik, dataset baru (docs/10 §7).
5. Selisih yang tidak melewati ambang tidak diberi kesimpulan kuat; M6 diuji di data yang sama dengan yang membentuk hipotesisnya, sehingga status Q4 hanya "kandidat".

## 6. Eksploratif (di luar aturan di atas, ditandai pasca-hoc)
M6/M7 pada fitur mentah docs/10 (belum pernah dilihat), hanya sebagai gambaran; tidak dipakai untuk keputusan.

## 7. Rencana eksekusi
Encode CRF 0 (±25 menit) → ekstraksi fitur CRF 0 (±70 menit) sambil encode CRF 35 → ekstraksi fitur CRF 35 (±70 menit) → metadata dan probe `uji_probe_deceptiv.py --fusi` per kondisi → `bandingkan_kondisi.py`. Total ±3 jam; laptop harus tetap menyala.

## 8. Hasil (dijalankan 19 Des 2026, 00.23–01.58; aturan §4 tidak diubah)
Pipeline selesai tanpa galat: 4.066 video × 2 kondisi (CRF 0 dan CRF 35), 0 gagal. Metadata hasil re-encode seragam: semua video 256×256, 24 fps, 60 frame, 2,5 s, h264, yuv420p. Nilai di bawah adalah AUROC [CI95 bootstrap pair_id, 2.000×]; tabel lengkap di `D:\Skripsi\data\hasil\deceptiv_seragam_crf00\`, `...crf35\`, `bandingan_seragam0_vs_mentah.csv`, `bandingan_crf35_vs_crf0.csv` (di luar repo; ringkasan di `HASIL.md` Run 8).

| Metode (lintas-Veo3) | mentah (docs/10) | seragam CRF 0 | seragam CRF 35 |
|---|---|---|---|
| M0′ metadata | 0,995 | 0,656 [0,618; 0,694] | 0,636 [0,599; 0,671] |
| M1′ satu frame | 0,888 | 0,882 [0,860; 0,904] | 0,852 [0,827; 0,875] |
| M2′ B0 (ReStraV) | 0,687 | 0,714 [0,679; 0,749] | 0,745 [0,712; 0,779] |
| M3′ B0 urutan diacak | 0,596 | 0,584 [0,547; 0,621] | 0,619 [0,583; 0,656] |
| M6 fusi | — | 0,880 [0,857; 0,902] | 0,860 [0,835; 0,884] |
| M7 fusi-acak | — | 0,880 [0,857; 0,902] | 0,853 [0,828; 0,877] |

Dalam-gabungan: M0′ 0,557 (CRF 0) dan 0,535 (CRF 35); M1′ 0,929 dan 0,888; M2′ 0,835 dan 0,829.

**Penerapan aturan §4 (apa adanya):**
- **Q1:** M0′ dalam-gabungan 0,557 < 0,90 → jalan pintas metadata teknis netral setelah wadah disamakan (pada data mentah 1,000). Catatan: pada lintas-Veo3 M0′ masih 0,656 (CRF 0) dan 0,636 (CRF 35), CI bawah > 0,5; yang tersisa kemungkinan bitrate (median bitrate CRF 35: Real 59 kb/s, Hunyuan 63, Open-Sora 79, Veo3 95), tidak diuji lebih jauh.
- **Q2:** ΔM1 (seragam CRF 0 − mentah) lintas-Veo3 = −0,006 [−0,010; −0,002] → memenuhi cabang "kekuatan satu frame berasal dari tampilan generator, bukan perbedaan wadah" (≥ −0,03 dan CI bawah > −0,05). Menyamakan wadah hampir tidak menurunkan satu frame.
- **Q3 (per kondisi):** G1′ terpenuhi di kedua kondisi (M2′ 0,714 dan 0,745 ≥ 0,70; CI bawah > 0,5; titik estimasi CRF 0 hanya sedikit di atas ambang, CI bawah 0,679). G2′ terpenuhi (M2′ − M3′ = +0,130 [+0,090; +0,171] dan +0,126 [+0,086; +0,165]). **G3′ GAGAL di kedua kondisi:** M2′ − M1′ = −0,168 [−0,208; −0,126] (CRF 0) dan −0,107 [−0,147; −0,065] (CRF 35); satu frame tetap lebih kuat daripada ReStraV.
- **Q4 fusi: GAGAL.** M6 − M1′ lintas-Veo3: −0,003 [−0,011; +0,006] (CRF 0, gagal) dan +0,008 [+0,0001; +0,016] (CRF 35, terpenuhi secara teknis dengan CI bawah +0,0001; tetapi aturan butuh kedua kondisi). M6 − M7: −0,0001 [−0,008; +0,008] (CRF 0) dan +0,007 [−0,001; +0,015] (CRF 35), keduanya gagal. Fitur lintasan tidak menambah apa pun di atas tampilan satu frame pada lintas-Veo3 (pada dalam-gabungan ada tambahan kecil +0,007 [+0,004; +0,011] di CRF 0, tetapi M6 − M7 hanya +0,005 [+0,001; +0,008]; aturan menguji lintas-Veo3).
- **Q5 ketahanan (Δ CRF 35 − CRF 0; "tahan" bila CI bawah > −0,03). Penting: tiap kondisi dilatih, dipilih (val), dan diuji pada fitur kondisi yang SAMA (satu berkas fitur per kondisi, `uji_probe_deceptiv.py --h5` terpisah). Jadi "tahan" di sini = latih dan uji pada kompresi yang sama. Transfer latih-bersih → uji-terkompresi (seperti H1 di ComGenVid) belum diuji di DecepTIV.**

| Metode | lintas-Veo3 | dalam-gabungan |
|---|---|---|
| M1′ satu frame | −0,031 [−0,046; −0,016], tidak tahan | −0,041 [−0,053; −0,030], tidak tahan |
| M2′ B0 | +0,031 [+0,005; +0,056], tahan | −0,006 [−0,026; +0,014], tahan |
| M6 fusi | −0,020 [−0,035; −0,006], tidak tahan | −0,041 [−0,053; −0,029], tidak tahan |

**Cabang peta keputusan (§4): "G3′ gagal dan Q4 gagal"** → tidak ada metode berbasis lintasan yang terbukti pada data ini; skripsi dibingkai ulang sebagai evaluasi terkontrol (audit jalan pintas, ketahanan kompresi) dan dibawa ke dosen. Tidak ada percobaan tambahan di atas ini; langkah lanjutan butuh pra-registrasi baru dan keputusan mahasiswa/dosen.

**Arti (fakta terukur, tanpa melampaui aturan):**
1. Jalan pintas metadata menghilang setelah wadah disamakan (1,000 → 0,557 dalam-gabungan), jadi audit re-encode memang diperlukan.
2. Satu frame tidak turun setelah wadah disamakan (Q2): kekuatannya berasal dari tampilan generator, bukan wadah. Batasan: re-encode tidak menghapus jejak kompresi lama di piksel (§5 butir 1), jadi "bukan wadah" tidak sama dengan "bukan artefak kompresi sebelumnya".
3. ReStraV (B0) membaca sinyal urutan frame yang nyata (G2′), tetapi sinyal itu lebih lemah daripada tampilan satu frame (G3′ gagal di kedua kondisi).
4. (Lihat koreksi di `docs/12` §6: pada transfer latih-bersih B0 turun lebih banyak daripada satu frame.) Pada kompresi berat CRF 35 (dilatih dan diuji pada kondisi yang sama, bukan transfer dari latih-bersih), ReStraV tidak turun (dalam-gabungan −0,006; lintas-Veo3 naik +0,031), sedangkan satu frame turun 0,03–0,04. Jadi selisih ReStraV − satu frame menyempit (−0,168 → −0,107), tetapi ReStraV tetap di bawah. Kenaikan M2′ di CRF 35 tidak punya penjelasan terverifikasi (hipotesis, belum diuji: kompresi menyamakan tekstur halus antar kelas); jangan disebut "kompresi membantu ReStraV".

**Batasan tambahan:** fusi M6 diuji di data yang membentuk hipotesisnya; hasil lintas-Veo3 hanya satu generator uji; satu kondisi kompresi berat (CRF 35) dan satu kontrol (CRF 0); resolusi 256 membuang detail halus; DecepTIV masih usulan, belum disetujui dosen.
