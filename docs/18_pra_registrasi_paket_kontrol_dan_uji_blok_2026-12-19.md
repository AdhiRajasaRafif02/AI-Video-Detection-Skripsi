# Pra-registrasi paket kontrol (A) dan uji pada blok klip yang belum dipakai (B), 19 Des 2026 malam

**Status:** aturan di bagian 3–5 dikunci SEBELUM ada angka baru dari paket A atau B. Dataset DecepTIV tetap **usulan, belum disetujui dosen**. Semua hasil berstatus kandidat; hasil lintas-Veo3 tetap eksploratif sampai ada dataset lain. ChatGPT hanya memberi saran (bukan hasil); keputusan di sini adalah usulan asisten yang diperiksa terhadap data.

## 1. Penilaian jawaban ChatGPT putaran 2
- **Rujukan terverifikasi (OpenAlex/arXiv):** Vahdati dkk. 2024 *Beyond Deepfake Images: Detecting AI-Generated Videos* (CVPRW 2024, DOI 10.1109/cvprw63382.2024.00443), DeLong dkk. 1988 (Biometrics, DOI 10.2307/2531595), DINOv2 (arXiv 2304.07193). Yang diverifikasi hanya **keberadaan dan judul**; isi paper Vahdati (H.264, perbandingan dengan detektor gambar) tidak saya baca (`[cek PDF]`). ChatGPT sendiri mengaku tidak menemukan paper untuk "foundation model beku + kompresi video".
- **Diadopsi:** istilah "uji pada blok klip yang belum dipakai" (bukan "terpisah-sumber"); blok nomor bersambung dengan gap di tiap batas peran dan semua versi satu klip di satu peran; satu perbandingan primer, sisanya deskriptif; manifes dikunci sebelum encode; kontrol paparan/normalisasi pada augmentasi; bootstrap blok sebagai uji sensitivitas; mengakui bahwa 800 pasangan yang pernah dipakai melatih tidak membuat uji ini "independen penuh".
- **Ditolak atau diubah:** (1) pemilihan konfigurasi pada val CRF 45 (ChatGPT menyarankan): **tidak**; CRF 45 tetap tidak dipakai melatih/memilih; seleksi hanya pada val CRF 0 dan 35. (2) Aturan "batas bawah CI > +0,03": tidak dapat diberi daya; diganti: titik estimasi ≥ +0,03 **dan** batas bawah CI 95% dua sisi > 0 (aturan ini juga menutup kelemahan docs/14 P1 yang tidak punya ambang besaran). (3) Ide statistik instabilitas skor antar-frame (Q4): ditunda; setiap varian tambahan pada uji lama menambah jalur bercabang. (4) Contoh ukuran sampel 1.230/440 pasangan hanya ilustrasi (satu perbandingan, asumsi independen); jangan dikutip sebagai kebutuhan.
- **Catatan jujur ChatGPT yang dipakai:** kalibrasi ambang tidak memperbaiki AUROC; ReStraV vs satu frame: jawaban jujur "satu frame lebih kuat; ReStraV diteliti karena metode yang disepakati dan pertanyaan penelitian mencakup efek kompresi pada fitur lintas-frame".

## 2. Audit ekor kemiripan klip (deskriptif, tanpa model)
Kosinus CLS frame pertama antar klip Real dalam kategori yang sama menurut selisih nomor (n pasangan; median; p95; p99; fraksi > 0,8):
| Selisih | n | median | p95 | p99 | frac > 0,8 |
|---|---|---|---|---|---|
| 1 | 1.021 | 0,495 | 0,925 | 0,955 | 0,206 |
| 2 | 938 | 0,297 | 0,850 | 0,928 | 0,089 |
| 3–5 | 2.632 | 0,203 | 0,637 | 0,847 | 0,016 |
| 6–10 | 4.365 | 0,186 | 0,488 | 0,601 | 0,0002 |
| 11–20 | 8.501 | 0,186 | 0,488 | 0,625 | 0,0001 |
| > 40 | ≈ 409.000 | ≈ 0,19 | ≈ 0,49 | ≈ 0,63 | ≈ 0,0003 |
Pada selisih ≥ 6 rata-rata **dan ekor** setara tingkat latar; pada 3–5 ekor masih tinggi. Gap antar peran ≥ 11 dipertahankan (margin). Keterbatasan: hanya kemiripan visual frame pertama; dua klip jauh dari video sumber yang sama tidak terdeteksi. Jadi kebocoran tingkat sumber **mungkin masih ada**; tanpa ID sumber ini tidak dapat dibuktikan.

## 3. Paket A: kontrol pada fitur tersimpan (split v1 lama; semuanya eksploratif)
Data/split/seed/epoch/hiperparameter = docs/14 (latih 800 pasangan, val 397, uji 418; CRF 0/35/45 sudah terekstrak). **Aturan paket A hanya memutuskan kandidat mana yang dibekukan untuk paket B**; bukan klaim.
**A0. Reproduksi docs/14 (gerbang):** simpan skor per video ke `.npz`. Hentikan dan perbaiki bila AUROC dalam-gabungan menyimpang > 0,005 dari docs/14: A0@CRF45 0,631; A1@45 0,747; M1c@45 0,847.
**A1. Kandidat (maks. tiga keluarga; semua LR dengan C ∈ {0,001; 0,01; 0,1; 1} dari val CRF 0+35, seperti M1):**
- K1 rata-rata probabilitas-AI 24 frame (LR dilatih pada frame tengah, diterapkan ke tiap 24 CLS; hanya rata-rata, bukan median).
- K2 rata-rata 24 embedding CLS lalu LR.
- K3 satu frame dengan paparan terkendali: K3a dilatih hanya CRF 35; K3b tiap video latih menyumbang SATU embedding frame tengah dari CRF 0 atau CRF 35 (acak seragam, seed tetap), normalisasi dari data latih model itu sendiri.
Regim latih "c" (hanya CRF 0) dan "a" (CRF 0+35). Kandidat dipilih pada val (rata-rata AUROC CRF 0 dan CRF 35, regim c; K3a/K3b dilatih sesuai definisinya). Kandidat terpilih = K* untuk paket B (sekunder, estimasi saja).
**A2. Aturan "manfaat" K\*:** pada uji CRF 45 dalam-gabungan: (K* c) − M1c ≥ +0,03 **dan** batas bawah CI 95% (bootstrap blok) > 0, **dan** (K* c) − M1c pada CRF 0 ≥ −0,01 (titik estimasi). Selain itu "tidak terbukti". Keduanya dilaporkan.
**A3. Kontrol paparan/normalisasi (deskriptif tanpa gerbang):** A1s = augmentasi dengan paparan sama (tiap pasangan menyumbang satu salinan acak CRF 0 atau 35 per langkah; tanpa konsistensi); A0p = latih hanya CRF 0 tetapi normalisasi dari gabungan 0+35. Laporkan A1s − A0, A1s − A1, A0p − A0 di CRF 45 (dalam-gabungan). Tafsir: bila A1s − A0 punya CI bawah > 0 dan ≥ separuh A1 − A0, keuntungan augmentasi bukan artefak paparan.
**A4. Deskriptif:** transfer Hunyuan→Open-Sora dan sebaliknya (latih hanya pasangan dengan fake generator itu: Real + fake; uji Real vs fake generator lain) untuk A0, A1, M1c, K*; rincian per kategori (Firefighter/Soldier/Weather); sensitivitas bootstrap blok untuk P1 (A2 − A1), P2 (A1 − A0), P4 (A2 − M1a), dan Δ M1c (CRF45 − CRF0) pada uji lama. **Definisi blok uji lama:** dalam tiap kategori, nomor bertetangga dengan selisih ≤ 5 membentuk satu blok (rantai); bootstrap meresampel blok. Klaim lama yang CI bawahnya > 0 pada resampel pasangan tetapi ≤ 0 pada resampel blok dinyatakan "tidak tahan terhadap ketergantungan klip".

## 4. Paket B: uji pada blok klip yang belum dipakai (konfirmatori terdaftar untuk klaim inti)
**Kolam:** 2.183 pasangan train resmi (hanya yang lolos pengecualian docs/10 untuk Real, Hunyuan, Open-Sora: 2.180). Pasangan ini **tidak pernah dipakai untuk evaluasi atau pemilihan model**; 800 di antaranya pernah dipakai melatih (boleh di peran mana pun). Veo3 tidak ada untuk sumber train, jadi paket B hanya dalam-generator (Hunyuan, Open-Sora); lintas-Veo3 tetap eksploratif.
**Manifes (dikunci, `eksperimen/restrav_reproduksi/split/deceptiv_manifest_blokB_v1.csv`, dibuat oleh `buat_manifest_blok_deceptiv.py`, seed 20261219):** blok = rentang nomor lebar 30 per kategori, diacak ke peran latih/val/uji 60/20/20 persen jumlah blok; gap: pasangan dalam 5 nomor dari batas dua blok berperan beda dibuang (jarak antar peran ≥ 11); peran latih/val = Real + SATU fake (pasangan lama mempertahankan fake-nya), peran uji = Real + Hunyuan + Open-Sora. Hasil: **1.826 pasangan** (latih 1.203, val 329, **uji 294**) setelah membuang 354 karena gap dan 3 karena pengecualian. Video total 3.946; 1.368 sudah punya fitur; **perlu encode + ekstrak 2.578 video per CRF** (Real 1.142, Hunyuan 737, Open-Sora 699) pada CRF 0, 35, 45 = 7.734 pasang encode/ekstrak (daftar: `deceptiv_manifest_blokB_baru.csv`). Perkiraan waktu dari catatan lama (encode ≈ 9–14 menit per CRF untuk beban ini, ekstraksi ≈ 0,39 detik/video): ±1,5–2 jam; ruang disk cukup (≈ 140 GB bebas); tidak ada unduhan.
**Desain = replikasi docs/14:** model A0, A1, A2 (λ ∈ {0,1; 1; 10} dari val), M1c, M1a; sama hiperparameter (10 epoch, batch 32, Adam 1e-3, 5 seed, bobot kelas), seleksi hanya pada val CRF 0+35, uji CRF 0/35/45 (45 tidak pernah dipakai melatih/memilih). Uji: Real vs gabungan Hunyuan+Open-Sora pada blok uji. Bootstrap = resampel blok (lebar 30 per kategori, sama dengan blok peran); sensitivitas: lebar 60 dan resampel pasangan. K* masuk sebagai model sekunder (estimasi) bila paket A memilihnya.
**Klaim primer (konfirmatori, tiga, tanpa koreksi ganda karena hanya tiga dan sudah ditetapkan):**
- PB1 augmentasi: A1 − A0 pada CRF 45 ≥ +0,03 dan batas bawah CI 95% > 0.
- PB2 penurunan: A0(CRF 45) − A0(CRF 0) ≤ −0,03 dan batas atas CI 95% < 0.
- PB3 satu frame tetap lebih kuat: A1 − M1c pada CRF 45 ≤ −0,03 dan batas atas CI 95% < 0.
Hasil: "terkonfirmasi" bila terpenuhi pada lebar blok 30; "tidak tahan" bila gagal pada lebar 60; "tidak konklusif" bila CI melintasi ambang. Daya: uji 294 pasangan cukup untuk selisih besar (≈ 0,06 ke atas bila SE mirip docs/14 dikali √(418/294); perhitungan kasar, bukan jaminan) sehingga klaim kecil (konsistensi +0,0045, selisih K*) hanya **estimasi dengan CI**, tidak ada gerbang.
**Sekunder deskriptif:** A2 − A1 (konsistensi), Δ M1c (CRF 45 − CRF 0), per generator dan per kategori.
**Batas klaim:** bukan konfirmasi eksternal; satu dataset, tiga topik, 256 px; ID sumber tidak ada; kebocoran sumber lintas blok mungkin tersisa.

## 5. Urutan dan keputusan
1. Commit docs/18 + manifes + skrip manifes (sebelum angka baru). 2. Skrip paket A, uji kecil, commit. 3. Jalankan A, terapkan aturan, catat, commit. 4. Encode + ekstrak paket B (latar belakang), skrip paket B, uji kecil, commit. 5. Jalankan B sekali, terapkan aturan, catat. Kalau A0 gagal mereproduksi docs/14, berhenti dan laporkan.
