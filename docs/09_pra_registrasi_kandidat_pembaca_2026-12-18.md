# 09 — Pra-registrasi uji kandidat solusi: pembaca lintasan yang dipelajari (18 Des 2026)

Ditulis dan di-commit SEBELUM skrip kandidat dijalankan. Konteks: pilot H1 (`docs/07` §10) menunjukkan B0 (ReStraV) datar sampai CRF 30 dan turun di CRF 40 (Δ = −0,039), sedangkan kelemahan terbesar adalah AUROC dasar (B0 0,835; B0-CLS 0,776). Dosen meminta solusi bila hasil jelek. Dokumen ini menguji **satu keluarga** solusi dari literatur, dengan data kita sendiri, tanpa menjanjikan hasil.

## 1. Dasar dari literatur (fakta, dibaca dari teks alphaXiv, halaman = PDF arXiv)
- **MOTSR** (arXiv 2612.04851v1, hlm. 2–5): menyimpan vektor penuh selisih orde-1 dan orde-2 fitur frame beku (CLIP ViT-L/14) dan mempelajarinya, bukan merangkum jadi statistik skalar; ablasi tanpa D1/D2 menurunkan AUC rata-rata 1,38 poin (Tabel 3, hlm. 8). Catatan: preprint v1, backbone CLIP, bukan DINOv2, kodenya belum dirilis; tabel robustness H.264 (lampiran §7.1, hlm. 11) hanya dibaca dari teks, **tabelnya belum dilihat**.
- **V-PVP** (arXiv 2607.15321v2, NeurIPS 2026, hlm. 4–9): pooling CLS/GAP membuang dinamika tingkat patch; pembaca ringan (±0,5 M parameter) di atas backbone beku mengalahkan fine-tuning penuh. Perlu token patch (belum disimpan di fitur kita). Konsisten dengan temuan kita B0-CLS (0,776) < B0 (0,835), tetapi itu bukan bukti.
- **VTC** (arXiv 2612.05826v2): backbone MobileNetV3, dilatih ujung ke ujung; dipakai hanya sebagai bukti tentang ReStraV (Tabel 12 hlm. 17; Gambar 5 hlm. 9: ReStraV sangat sensitif terhadap sampling antar-shot), **bukan kandidat**.
- Karya-karya ini sudah mempelajari selisih orde-2 di ruang fitur; **tidak ada klaim "pertama"**. Kontribusi yang bisa diklaim hanya: DINOv2/ReStraV di bawah H.264 CRF bertingkat dengan audit jalan pintas.

## 2. Kandidat (maksimum 4 + 1 ablasi; tidak ada tambahan setelah melihat hasil)
Masukan semua: lintasan CLS DINOv2 `cls` [24 × 384] per video (sudah diekstrak; sumber dan 5 CRF untuk video test). Semua memakai **pooling mean+std atas waktu (tidak peka urutan, tanpa embedding posisi)** supaya tidak mempelajari pola spasi frame akibat FPS.
- **C1**: hanya Δz (23×384) dan Δ²z (22×384). Per orde: normalisasi dari train → LayerNorm → Linear(384→d) → GELU → mean+std atas waktu → gabung → MLP head.
- **C2**: C1 + z mentah (cabang ketiga, analog cabang temporal MOTSR).
- **C3**: mean dan std atas waktu dari |Δz| per kanal (768-D) → MLP.
- **C4**: C1 + 21 fitur ReStraV asli (CLS+patch, dinormalisasi dari train) digabung di head (menjaga bingkai "memperluas ReStraV").
- **Z0 (ablasi, bukan kandidat)**: hanya z mentah (mean+std). Menjawab: apakah keuntungan berasal dari tampilan/isi, bukan dinamika.
- Pembanding yang sudah terukur: B0 (0,8351 ± 0,0027 per seed; ensemble 0,8376), B0-CLS (0,7760 ± 0,0034).

## 3. Protokol
Split v2 (`dipakai`); latih hanya di train; normalisasi dari train; bobot kelas; 5 seed (0–4); BCE; Adam lr 1e-3; maks 40 epoch dengan **pilih epoch terbaik berdasarkan AUROC val**; grid d ∈ {32, 64} (dropout 0,3, weight decay 1e-3 tetap). **Pemilihan kandidat dan d berdasarkan rata-rata AUROC val saja.** Test disentuh sekali: kandidat terpilih + Z0, dievaluasi di source dan CRF 0/10/20/30/40 (irisan 1.019 video, sama dengan pilot), skor = rata-rata 5 seed (1 − P(real) dibalik ke arah "AI"). Bootstrap berpasangan 2.000×, seed 12345, resampel per kelompok di dalam sumber (sama dengan `eval_h1.py`). Tanpa augmentasi kompresi (data latih terkompresi belum ada; itu fase berikutnya).

## 4. Aturan keputusan "kandidat berhasil" (ditetapkan sebelum hasil)
Semua harus terpenuhi untuk kandidat terpilih C:
1. **Kualitas dasar:** CI95 berpasangan dari (AUROC_C − AUROC_B0) pada source test, batas bawah > 0.
2. **Ketahanan:** AUROC_C(CRF 40) − AUROC_B0(CRF 40) memiliki batas bawah CI95 berpasangan > 0, **dan** Δ_C(40) = AUROC_C(CRF 40) − AUROC_C(source) tidak lebih buruk daripada −0,039 (Δ B0).
3. **Jalan pintas:** pada subset FPS dicocokkan (MSVD 30 fps vs Sora; MSVD 24–25 fps vs VEO3) dan subset resolusi dicocokkan (MSVD ≥ 700p vs VEO3), AUROC_C ≥ AUROC_B0 (titik) dan ≥ 0,80.
4. **Bukan sekadar tampilan:** AUROC_C(source) ≥ AUROC_Z0(source) + 0,01 (titik).
Hasil bertingkat: 1–4 terpenuhi = **berhasil**; 1 terpenuhi tetapi 2 tidak = **meningkatkan dasar, ketahanan belum**; 1 tidak terpenuhi = **tidak berhasil di CLS saja** (tidak berarti keluarga metode gagal: token patch belum diuji). Jika 3 atau 4 gagal, klaim keberhasilan dicabut walau 1–2 terpenuhi.

## 5. Rencana cadangan (ditulis sekarang)
- *Tidak berhasil di CLS saja:* fase 2 = pembaca bergaya V-PVP; ubah ekstraksi agar menyimpan juga mean |Δpatch| per pasangan frame (384-D) untuk source dan test terkompresi (±1,7 jam + ±1,5 jam; **minta izin dulu**).
- *Ketahanan belum:* fase berikut = data latih terkompresi (B1 `docs/08` §7) + pembaca terpilih; butuh encode dan ekstraksi data latih (±9 jam per 2 CRF; minta izin dulu).
- Keterbatasan yang sudah diketahui: satu dataset, dua generator, satu sumber real; hasil ini tidak boleh digeneralisasi.


## 6. Hasil (ditulis 18 Des 2026, setelah uji; aturan di atas tidak diubah)
Keputusan §4: **KLAIM DICABUT**. C2 (terpilih dari val) mendapat 0,9948 pada test source, tetapi Z0 (hanya tampilan frame) juga 0,9948; selisih C2 − Z0 = −0,0000 [−0,0004; +0,0004]. Rincian dan tabel di `eksperimen/restrav_reproduksi/HASIL.md` Run 6. Catatan keterbukaan: kriteria 3 (subset FPS/resolusi) tidak mampu mendeteksi kebocoran tampilan; kontrol tampilan harus berupa kontrol isi/tampilan, bukan hanya FPS/resolusi. Tidak ada percobaan tambahan setelah melihat hasil; langkah berikutnya perlu pra-registrasi baru.
