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
