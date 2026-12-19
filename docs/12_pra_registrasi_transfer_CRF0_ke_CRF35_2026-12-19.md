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
