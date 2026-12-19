# Pra-registrasi: latih pada CRF 0, uji pada CRF 35 (DecepTIV seragam) — 19 Des 2026 (ditulis dan di-commit SEBELUM hasil)

Status: **usulan asisten; mahasiswa menyetujui dijalankan (pesan 19 Des: "Ya, jalankan"); belum dibahas dengan dosen.** Ambang adalah pilihan saya, kecuali δ = 0,03 yang sama dengan docs/07 dan docs/11.

## 1. Pertanyaan
`docs/11` §8 Q5 mengukur "tahan" dengan melatih dan menguji pada kondisi kompresi yang SAMA. Pilot H1 di ComGenVid (docs/07) mengukur hal lain: detektor dilatih pada video bersih lalu diuji pada video terkompresi. Pertanyaan di sini: **pada data DecepTIV yang sudah diseragamkan, apakah detektor yang dilatih pada CRF 0 turun ketika diuji pada CRF 35?** Tidak ada encode, ekstraksi, atau unduhan baru; fitur `deceptiv_seragam_crf00.h5` dan `..._crf35.h5` sudah ada.

## 2. Prosedur (`uji_transfer_deceptiv.py`)
- Latih: fitur CRF 0 split train; normalisasi, pemilihan C, dan seluruh pemilihan model dari CRF 0 train/val saja. Tidak ada informasi CRF 35 dipakai untuk melatih atau memilih.
- Uji: split test, dua kali dengan model yang sama: fitur CRF 0 (baseline) dan fitur CRF 35 (transfer). Video sama, hanya kondisi kompresi yang berbeda.
- Metode: M1 satu frame, M2 B0 (5 seed), M3 B0-acak, M6 fusi, M7 fusi-acak (definisi docs/10 §5 dan docs/11 §3). M0 metadata tidak diuji (bitrate bergeser skala menurut CRF, perbandingannya tidak bermakna).
- Bootstrap berpasangan atas pair_id test, 2.000 resampel, seed 12345; resampel yang sama untuk kedua kondisi uji.
- Set uji: lintas-Veo3 dan dalam-gabungan (Hunyuan+Open-Sora), keduanya dilaporkan.

## 3. Aturan membaca hasil (ditetapkan sekarang)
- **R1 transfer:** Δ_transfer(M) = AUROC(latih CRF 0, uji CRF 35) − AUROC(latih CRF 0, uji CRF 0), untuk M1, M2, M6, pada tiap set uji. "Tahan" bila CI bawah > −0,03; "turun jelas" bila CI atas < −0,03; selain itu "tidak konklusif". Ini aturan yang sama dengan docs/07/docs/11 Q5.
- **R2 (G3″):** pada uji CRF 35 dengan model latih-CRF 0, M2 − M1 lintas-Veo3: batas bawah CI > 0 → ReStraV melampaui satu frame setelah transfer; selain itu tidak.
- **R3 (G2″):** M2 − M3 pada uji CRF 35, lintas-Veo3, CI bawah > 0 → sinyal urutan frame bertahan setelah transfer.
- Dilaporkan tanpa keputusan: Δ M3 dan M7, selisih M6 − M1 dan M6 − M7 pada transfer (status fusi tetap "gagal" menurut docs/11 Q4 kecuali pra-registrasi baru).
- Perbandingan dengan model yang dilatih pada CRF 35 (docs/11 §8) hanya deskriptif.

## 4. Peta keputusan
- M2 "tahan" dan M1 "turun jelas" → ada perbedaan ketahanan yang nyata antara tampilan dan lintasan pada transfer; selisih M2−M1 tetap dilaporkan menurut R2 (bukan klaim "ReStraV lebih baik" bila R2 tidak terpenuhi).
- M2 "turun jelas" → ketahanan ReStraV di DecepTIV tidak bertahan pada transfer; melengkapi H1 ComGenVid.
- Lainnya → dilaporkan sebagai tidak konklusif. Tidak ada percobaan tambahan; langkah lanjutan butuh pra-registrasi baru.

## 5. Batasan sebelum hasil
Satu tingkat kompresi (CRF 35), satu uji lintas-generator (Veo3), dua generator latih, dataset usulan belum disetujui dosen; jejak kompresi lama di piksel tidak hilang (docs/11 §5); selisih yang tidak melewati ambang tidak diberi kesimpulan kuat.

## 6. Hasil (dijalankan 19 Des 2026 setelah aturan di-commit `0d6f034`; satu kali jalan, tanpa perubahan)
Latih pada CRF 0, uji pada CRF 0 dan CRF 35 (video test sama). AUROC [CI95 bootstrap pair_id, 2.000×]; tabel lengkap di `D:\Skripsi\data\hasil\deceptiv_transfer\` (auroc.csv, selisih.csv, log.txt; di luar repo).

| Metode | Set uji | uji CRF 0 | uji CRF 35 | Δ transfer (35 − 0) | Keputusan R1 |
|---|---|---|---|---|---|
| M1 satu frame | dalam-gabungan | 0,929 | 0,882 | −0,047 [−0,058; −0,036] | turun jelas |
| M2 B0 | dalam-gabungan | 0,835 | 0,746 | −0,090 [−0,118; −0,061] | **turun jelas** |
| M6 fusi | dalam-gabungan | 0,936 | 0,887 | −0,049 [−0,060; −0,038] | turun jelas |
| M1 satu frame | lintas-Veo3 | 0,882 | 0,841 | −0,041 [−0,055; −0,027] | tidak konklusif |
| M2 B0 | lintas-Veo3 | 0,714 | 0,681 | −0,033 [−0,068; +0,001] | tidak konklusif |
| M6 fusi | lintas-Veo3 | 0,880 | 0,846 | −0,034 [−0,048; −0,020] | tidak konklusif |

- **R2 (G3″) tidak terpenuhi:** M2 − M1 lintas-Veo3 pada uji CRF 35 = −0,161 [−0,201; −0,115]. Satu frame tetap jauh di atas ReStraV setelah transfer.
- **R3 (G2″) terpenuhi:** M2 − M3 lintas-Veo3 pada uji CRF 35 = +0,085 [+0,039; +0,133] (dalam-gabungan +0,062 [+0,025; +0,102]). Sinyal urutan frame masih ada, tetapi menyusut dari +0,130 (uji CRF 0). Deskriptif per generator: pada Hunyuan selisih M2 − M3 di CRF 35 hanya +0,004 [−0,042; +0,051] (hampir hilang), pada Open-Sora +0,121 [+0,080; +0,167].
- Dilaporkan tanpa keputusan: M3 (B0-acak) tidak turun saat transfer (dalam-gabungan +0,017 [−0,001; +0,033]); M6 − M1 dan M6 − M7 pada uji CRF 35 lintas-Veo3 +0,004 [−0,004; +0,013] dan +0,006 [−0,002; +0,015]: fusi tetap tidak menambah (status Q4 docs/11 tidak berubah).

**Cabang peta keputusan (§4):** "M2 turun jelas" berlaku pada dalam-gabungan (ketahanan ReStraV tidak bertahan pada transfer); pada lintas-Veo3 semua metode tidak konklusif. Cabang "M2 tahan dan M1 turun jelas" **tidak** berlaku: satu frame juga turun jelas pada dalam-gabungan, dan besarnya (−0,047) lebih kecil daripada B0 (−0,090). Selisih kedua penurunan itu tidak diuji secara terdaftar; hanya deskriptif.

**Pembanding deskriptif dengan model yang dilatih pada CRF 35 (docs/11 §8; bukan uji, model berbeda):** B0 dalam-gabungan 0,829 (latih-uji CRF 35) vs 0,746 (transfer); B0 lintas-Veo3 0,745 vs 0,681; satu frame dalam-gabungan 0,888 vs 0,882 dan lintas-Veo3 0,852 vs 0,841. Jadi melatih pada video terkompresi memulihkan sebagian besar penurunan B0 (±0,08 pada dalam-gabungan) tetapi hampir tidak mengubah satu frame. Ini **hipotesis yang konsisten dengan B1 (latih pada video terkompresi), belum diuji secara terdaftar**; uji formalnya butuh pra-registrasi baru.

**Arti (fakta terukur):** (1) dengan data DecepTIV yang diseragamkan, ReStraV yang dilatih pada video bersih turun saat diuji pada CRF 35 (dalam-gabungan −0,090), tidak bisa dibandingkan langsung dengan ComGenVid (H1: datar sampai CRF 30, turun hanya di CRF 40) karena CRF, resolusi (256 px, bitrate 59–95 kb/s), sumber, dan dataset berbeda; (2) ReStraV turun lebih banyak daripada satu frame, tetapi satu frame tetap jauh lebih kuat; (3) sinyal urutan frame bertahan di generator Open-Sora tetapi hampir hilang di Hunyuan pada transfer.

**Koreksi atas kesimpulan docs/11 §8 butir 4:** "ReStraV tahan CRF 35" hanya berlaku bila dilatih pada video terkompresi. Pada transfer (latih bersih, uji terkompresi) B0 turun lebih banyak daripada satu frame pada dalam-gabungan (selisih B0 − satu frame melebar −0,094 → −0,137; pada Veo3 hampir tidak berubah −0,168 → −0,161); jangan memakai "selisih menyempit" sebagai petunjuk. Hipotesis B1 hanya bisa berstatus "kandidat": ia muncul dari melihat test yang sama (418 pasangan), dan B1 pun tidak melampaui satu frame (B0 latih-CRF 35: 0,829/0,745 vs satu frame 0,888/0,852), jadi B1 perbaikan ketahanan ReStraV, bukan solusi yang mengalahkan tampilan. Konfirmasi butuh data lain (generator DecepTIV lain atau CoCoVideo). Desain latih (CRF 35 saja vs campuran CRF 0+35) harus diputuskan di pra-registrasi baru.

**Batasan:** satu tingkat kompresi, satu generator uji lintas (Veo3, CI lebar sehingga tidak konklusif), hanya dua generator latih, dataset usulan belum disetujui dosen, jejak kompresi lama di piksel tidak hilang (docs/11 §5); perbedaan antara penurunan B0 dan satu frame dan perbandingan dengan model latih-CRF 35 bersifat deskriptif.
