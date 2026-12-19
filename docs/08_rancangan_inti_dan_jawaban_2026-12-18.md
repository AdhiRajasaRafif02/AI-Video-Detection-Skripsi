# Rancangan inti, jawaban atas telaah kritis, dan bahan bimbingan (18 Des 2026)

**Status dokumen:** usulan asisten + hasil eksperimen nyata + fakta dari literatur, dipisahkan dengan jelas di tiap bagian. Tidak ada yang di sini yang sudah disetujui dosen. Pilot H1 **sedang berjalan** saat dokumen ini ditulis; tidak ada angka kompresi di sini (lihat `HASIL.md` setelah pilot selesai). Aturan keputusan H1 ada di `docs/07` dan tidak diulang.

Dokumen ini menjawab butir-butir di `docs/06` bagian B (B1–B10) dan pertanyaan mahasiswa 18 Des 2026.

---

## 1. H1: bisa diselesaikan sekarang?

**Ya, sebagian besar bisa dalam sehari.** Fakta (terukur): re-encode ±1,9 detik/video, ekstraksi ±0,8–1,7 detik/video, jadi satu kondisi CRF pada split test (1.019 video) ±32 menit encode + ±20 menit ekstraksi. Lima kondisi (CRF 0, 40, 20, 30, 10) ±3 jam dengan encode dan ekstraksi tumpang-tindih (`jalankan_pilot_h1.py`). Evaluasi (`eval_h1.py`) hitungan menit. GTX 1650 4 GB cukup; tidak perlu sewa GPU.

Yang **tidak** bisa diselesaikan hari ini: kesimpulan "H1 terbukti" sebelum angkanya keluar. Aturan keputusan sudah dikunci di `docs/07` sebelum ada hasil kompresi.

### Temuan saat menguji pipeline (nyata, sebelum hasil kompresi)
- Beberapa klip MSVD punya `start_time` ≠ 0. Tanpa `-copyts`, ffmpeg menggeser timestamp dan sampler ReStraV (berbasis waktu) memilih frame yang bergeser satu langkah. Dengan `-copyts`, 10 dari 12 video uji menghasilkan 21 fitur identik persis pada CRF 0; 2 klip MSVD (59,94 fps, VFR) masih bergeser satu frame (selisih waktu ±0,7 ms). Karena itu **CRF 0 dijalankan di seluruh split test sebagai kontrol terukur**, dengan aturan rujukan bersyarat di `docs/07` (Perubahan 1–3).
- Aturan pengeluaran video (durasi < 2,0 s atau FPS < 11,5) tepat mengenai 7 klip MSVD yang semuanya memang punya frame kembar (jarak antar-frame = 0). Sisa klip dengan frame kembar: 3 MSVD + 2 Sora, **semuanya di train, tidak ada di test**. Dilaporkan sebagai batasan residual.

### Hasil tak terduga dari literatur yang sudah jadi prior H1 (fakta)
Cakiroglu dkk. (arXiv 2606.31004v2), Tabel A13 (hlm. 32): re-encode H.264 biasa pada FPS asli (CRF 23) nyaris tidak menggeser false-positive rate ReStraV pada klip real (0,04 → 0,03 untuk ReStraV yang dilatih di GenVidBench); yang menggesernya adalah langkah resample ke 8 fps (naik ke 0,78). Ini FPR pada threshold tetap, bukan AUROC, dan CRF 40 jauh lebih berat daripada CRF 23. Tetapi hasil "H1 tidak didukung" atau "tidak konklusif" adalah hasil yang **realistis**, bukan tidak mungkin. Karena itu rencana cadangannya ditulis di `docs/07` bagian 9 sekarang, bukan setelah hasil keluar.

---

## 2. "Source" bukan titik acuan yang setara: apa masalahnya, dan apakah ComGenVid tetap boleh jadi basis?

**Jawaban singkat: boleh, dengan klaim yang dibatasi.** Perbandingan berpasangan pada video yang sama (source vs versi terkompresinya) tetap sah. Yang tidak boleh adalah menyebut source sebagai "video tanpa kompresi".

Masalahnya (tiga lapis):
1. **Source sudah terkompresi, dan berbeda per kelas** (fakta dari metadata ComGenVid dan probe 18 Des). Metadata teknis saja (FPS + durasi + jumlah frame) memisahkan real dari AI pada AUROC **1,000** di split test; resolusi + aspek 0,956; bitrate + ukuran 0,935. Dataset terpisah sempurna secara teknis.
2. **CRF yang sama tidak menurunkan kualitas kedua kelas dengan besar yang sama.** Pada uji 12 video: bitrate MSVD turun dari ±8,2 ke ±0,7 Mbps pada CRF 20, Sora dari ±1,4 ke ±1,2, VEO3 dari ±5,5 ke ±3,7. File Sora sudah "lebih terkompresi daripada CRF 20" sejak awal. Jadi Δ(CRF) per kelas bercampur dengan sejarah kompresi awal. Pilot melaporkan bitrate per kelas supaya ini terlihat.
3. **Re-encode bisa menghapus jejak codec sumber.** Penurunan AUROC bisa sebagian berasal dari hilangnya jalan pintas, bukan dari rusaknya sinyal generatif.

Kontrol yang sudah dilakukan (nyata, pada B0 yang ada, tanpa CI): AUROC pada subset yang FPS atau resolusinya dicocokkan: MSVD 30 fps vs Sora 0,813 (n=549); MSVD 24–25 fps vs VEO3 0,867 (n=423); MSVD landscape vs Sora landscape 0,861 (n=407); MSVD ≥ 700p vs VEO3 0,821 (n=384, real hanya 44). Jadi 0,834 **bukan hanya** artefak FPS, resolusi, atau orientasi, tetapi ini belum membuktikan B0 memakai jejak generatif (jalan pintas codec dan konten belum tersingkir).

Yang tidak bisa diukur di ComGenVid: **real-vs-real floor** (Cakiroglu dkk., 2026: AUROC detektor untuk membedakan dua koleksi real berbeda) karena hanya ada satu sumber real (MSVD). Ini dicatat sebagai batasan, bukan dijanjikan.

---

## 3. Batas atas (latih ulang pada CRF yang sama): perlu?

**Ya, tetapi hanya di CRF terberat.** Alasan: tanpa batas atas, penguji bertanya "berapa maksimum yang mungkin dicapai di CRF ini?", sehingga kenaikan P3 tidak bisa ditafsir (apakah sudah dekat batas atau masih jauh). Tetapi batas atas di semua CRF mahal dan tidak menambah argumen. **Usulan:** satu batas atas (B0 dilatih dan diuji pada CRF 40, atau CRF terberat yang dipakai). Aturan sudah di `docs/07` bagian 7.

---

## 4. Bootstrap dan aturan keputusan

Sudah ditulis dan dikunci di `docs/07` (bagian 5–7): bootstrap berpasangan 2.000×, resampel di dalam sumber, MSVD per YouTube ID, ambang praktis δ = 0,03 AUROC, aturan "M lebih baik dari R". Tidak ada yang rumit di luar itu. Angka dasar untuk membaca selisih: simpangan baku antar-seed B0 ±0,003–0,004; setengah lebar CI 95% bootstrap AUROC B0 pada 1.019 video test ±0,025 (0,8376 [0,811; 0,863], 2.000 resampel).

---

## 5. Angka 0,834 vs paper: versi final

**Fakta dari paper (arXiv 2507.00583v4, 3 Feb 2026; halaman = halaman PDF arXiv v4, bukan prosiding NeurIPS):**
- Pengaturan: MLP; 50.000 video AI (10.000 masing-masing dari Pika, VideoCrafter2, Text2Video-Zero, ModelScope, Sora, dari VidProM) vs 50.000 video real dari DVSC2023; split 50/50; threshold dioptimalkan di train untuk F1 (hlm. 5–6).
- **Tabel 1 (hlm. 6):** MLP Acc 94,17; AUROC 98,63. Abstrak (hlm. 1) menulis akurasi 97,17%. **Paper tidak konsisten dengan dirinya sendiri; tidak diketahui mana yang salah ketik.** Pakai Tabel 1 dan catat selisihnya.
- Zero-shot Veo3 (hlm. 8–9): 200 video Veo3 vs 200 real, Acc 83,2; F1 85,1; **AUROC 86,9**. Tanpa CI.
- "Future generator" Sora (Tabel 3, hlm. 8): Acc 80,05; mAP 92,85.
- Teks hlm. 5 menulis z ∈ R^75.648 dengan "384 CLS + 196 patch"; kode resmi menghasilkan 98.688-D (lihat `PERUBAHAN.md`).
- Paper menyatakan jendela 2 detik cocok untuk video ≈ 2–5 detik dengan 12–30 FPS (hlm. 5): dasar aturan `dipakai` kita.

**Evaluasi ulang independen (angka mereka sendiri; semuanya pengaturan berbeda satu sama lain dan dengan kita):**
- **Michels dkk. (arXiv 2607.00948v2, 6 Okt 2026), Tabel 4 (hlm. 9)**, ReStraV dilatih ulang dengan pipeline seragam (8 fps selama 2 detik; video < 8 fps atau < 2 detik dibuang): AUC awal 0,7130 (GenVideo), 0,8488 (VidProM), 0,6332 (Over-Coherence), 0,7187 (WaveRep), 0,5154 (GenBuster++, hampir acak). Setelah dataset diseimbangkan gerakannya: turun 0,05–0,09 pada empat dataset pertama. Pada VidProM, 18.715 dari 24.997 video AI uji memicu pengulangan frame vs 2 dari 24.999 video real (hlm. 4); satu fitur saja (jarak minimum) menyamai ReStraV (AUC rata-rata 0,9324 vs 0,9859, Tabel 2, hlm. 5).
- **MTOR (arXiv 2610.06378v1)**, ReStraV dengan kode resmi: VidProM mean AUC **77,70** (Tabel X, hlm. 10); GenVideo 92,49 (Tabel IV, hlm. 7); GenVidBench 82,57 (Tabel XII, hlm. 11).
- **Cakiroglu dkk. (arXiv 2606.31004v2):** ReStraV pada GenVidBench 0,85 sebagai dikirim dan 0,60 setelah re-encode seragam (abstrak hlm. 1; Tabel A14); penurunan ini berasal dari langkah resample 8 fps, bukan dari kompresi H.264 CRF 23 (Tabel A13, hlm. 32; teks hlm. 10–11). Di pengaturan lain (LOGO, bacaan linear bersama) skor 0,931 ± 0,001 (Tabel A2, hlm. 22). Jangan dicampur.

**Penempatan hasil kita:** AUROC 0,835 ± 0,003 (B0 bersih, split v2) berada di dalam rentang evaluasi ulang independen (0,52–0,93 menurut angka di atas, dari pengaturan yang berbeda-beda), jauh di bawah 0,986. Dari benchmark yang sama dengan paper (VidProM), dua evaluasi ulang independen mendapat 0,777 (MTOR) dan 0,849 (Michels, pipeline seragam); jadi selisih terhadap 0,986 bukan khas data kita. Pembanding paling dekat dalam jenis eksperimen: zero-shot Veo3 paper (0,869) dengan MSVD vs VEO3 kita (0,846 ± 0,006), tetapi pengaturannya berbeda (paper: dilatih di VidProM lalu diuji di Veo3; kita: dilatih dan diuji di ComGenVid). **Selisih dengan 0,986 tidak bisa diatribusikan ke satu penyebab**; kita tidak mengklaim reproduksi gagal atau berhasil, hanya bahwa B0 kita adalah baseline pada data ini.

**Probe satu fitur (nyata, 18 Des, split v2 test, tanpa CI):** AUROC fitur terbaik tunggal 0,712 (`mx_t`), 0,706 (`mu_t`), 0,701 (`var_d`); jarak antar-frame minimum (`mn_d`) hanya 0,497 (MSVD vs Sora) dan 0,573 (MSVD vs VEO3). Jadi pada ComGenVid yang sudah disaring, **tidak ada jalan pintas satu fitur seperti yang ditemukan Michels dkk. di VidProM**; MLP (0,835) jelas di atas fitur tunggal terbaik.

---

## 6. "Karya terdahulu yang sangat dekat": maksudnya dan apakah ini masalah

**Maksudnya:** penguji akan bertanya "apa yang baru dibanding yang sudah ada?". Tiga karya mendekati topik kita (semua dibaca dari teks alphaXiv; halaman = halaman PDF arXiv; PDF aslinya belum dibuka langsung):
1. **MTOR** (Wang dkk., arXiv 2610.06378v1): ReStraV sebagai baseline di 12 gangguan termasuk H.264 QP 23/30/38 (Fig. 4, hlm. 15). Teks hanya memberi agregat (rata-rata AP ReStraV 87,91%, rentang 16,38 poin, hlm. 15); angka per-QP hanya ada di grafik batang. MTOR tidak menawarkan perbaikan untuk ReStraV (metodenya sendiri).
2. **Cakiroglu dkk.** (arXiv 2606.31004v2): satu CRF saja (23, "plain re-encode", Tabel A13 hlm. 32); tidak menyapu CRF. Hasilnya: re-encode CRF 23 pada FPS asli nyaris tidak menggeser false-positive rate ReStraV; yang menggesernya adalah resample 8 fps. Kalimat batasan hlm. 14–15 ("bit per frame, yang disesuaikan CRF, tidak diprobe") menyangkut isyarat container pada pola frame, **bukan** klaim bahwa efek CRF terhadap detektor belum dikaji; jangan ditafsirkan sebagai celah yang mereka akui.
3. **Michels, Jorissen, Michiels** (arXiv 2607.00948v2, 6 Okt 2026; judul terverifikasi di OpenAlex): audit bias sampling dan gerak pada empat detektor termasuk ReStraV. Temuan yang paling relevan: (a) sampler ReStraV mengulang frame untuk video < 12 fps atau < 2 detik (hlm. 4); (b) AI-generated memiliki jarak antar-frame **lebih rendah** daripada real, berlawanan dengan Fig. 5 paper ReStraV (hlm. 4–5, Fig. 1); (c) blur 7×7 pada satu frame acak video AI menurunkan AUC ReStraV rata-rata −0,22 (Tabel 4, hlm. 9, teks hlm. 8). Michels tidak menguji kompresi H.264.

**Apakah ini masalah?** Bukan masalah fatal, tetapi membatasi apa yang boleh diklaim:
- Tidak boleh mengklaim sebagai yang pertama menguji ReStraV pada kompresi (MTOR sudah), dan tidak boleh mengklaim sebagai yang pertama menemukan jalan pintas ReStraV (Michels dan Cakiroglu sudah).
- Kontribusi yang masih terbuka menurut yang sudah dibaca: **analisis berpasangan (video yang sama, source vs CRF bertingkat) pada kedua kelas, dengan CI**, plus **metode peningkatan** dan bukti eksperimennya. Ini hanya berarti "belum ditemukan di tiga karya yang dibaca", **bukan** bukti bahwa tidak ada karya lain.
- Paragraf kebaruan **belum boleh ditulis** sebelum pencarian literatur lebih luas (di luar tiga karya ini) dilakukan dan diverifikasi.
- Bila H1 ternyata tidak didukung, karya Cakiroglu justru konsisten dengan temuan itu; kontribusi bergeser ke karakterisasi (rencana cadangan `docs/07` §9).

**Pertanyaan penguji yang bisa diantisipasi dari bagian ini:**
- "Paper bilang video alami lebih lurus (curvature rendah); data Anda sendiri bilang real justru lebih melengkung (μθ real 100,05° vs AI 94,14°, gap +5,91° [+4,91; +6,92]; `docs/07` Perubahan 5). Bagaimana ini dijelaskan?" Jawaban jujur: arahnya sejalan dengan Michels dkk. (arah distance juga berlawanan dengan paper); penjelasan (kualitas rendah klip MSVD yang sudah berderau, motion real lebih besar) **hipotesis yang belum diuji**. Varians curvature `var_t` real lebih tinggi sesuai paper.
- "Apakah B0 Anda hanya mengukur gerak yang lebih besar di video real?" Michels menunjukkan ini pada VidProM. Pada kita: probe fitur tunggal terbaik 0,712 vs 0,835 MLP; `mu_d` tunggal 0,544 (vs Sora) dan 0,685 (vs VEO3). Belum ada kontrol penyeimbangan gerak seperti milik Michels; kandidat kontrol lanjutan.

---

## 7. Cakupan inti ("pasti berjalan") vs opsional

Prinsip: setiap komponen inti harus (a) berjalan di GTX 1650 4 GB, (b) selesai dalam jumlah jam yang bisa diprediksi dari pengukuran, (c) menjawab satu pertanyaan penelitian.

| Tingkat | Komponen | Fungsi | Biaya (terukur/perkiraan) |
|---|---|---|---|
| **Inti** | B0 (CLS+patch, 21 fitur) | Baseline ReStraV asli | Selesai (AUROC 0,835 ± 0,003) |
| **Inti** | B0-CLS (CLS saja) | Baseline sebanding dengan projector berbasis CLS | **Selesai: AUROC 0,776 ± 0,003** |
| **Inti** | H1: B0 pada source dan CRF {0, 10, 20, 30, 40} di split test | Bukti masalah (gerbang keputusan) | Sedang jalan (±3 jam) |
| **Inti** | B1: B0-CLS dilatih pada campuran source + CRF latih | Pembanding "cukup augmentasi saja" | menit setelah data ada |
| **Inti** | P3: projector linear + BCE + loss konsistensi | Metode yang diusulkan | menit–jam (input CLS 384-D) |
| **Inti** | P2: projector tanpa loss konsistensi | Satu-satunya ablasi: efek loss konsistensi | menit–jam |
| **Inti** | Batas atas di CRF terberat | Plafon | satu latih |
| **Inti** | Data latih terkompresi: seluruh 5.093 video di 2 CRF latih (dipilih setelah pilot) | Pasangan untuk P3 dan B1 | encode 2 × ±2,7 jam + ekstraksi 2 × ±1,7 jam ≈ **9 jam (1–2 malam)** |
| Pembanding klasik | P-A: kompensasi linear bentuk-tertutup (lihat bagian 8) | Menjawab "kenapa tidak WCCN/NAP biasa?" | eigenproblem 384×384, detik |
| Opsional | P1, P4 (kontrastif), ablasi distance vs curvature, CRF tak terlihat, codec lain, dataset tambahan | Pengayaan | hanya bila waktu tersisa |

**Yang dihapus dari rencana awal:** B0–P4 sebagai deretan penuh dan batas atas di semua CRF. Satu ablasi (P2), satu batas atas. Perkiraan total komputasi inti: ±12 jam mesin, bukan puluhan.

**Yang bisa menggagalkan rencana ini** (jujur): (a) H1 tidak didukung (rencana cadangan `docs/07` §9); (b) P3 tidak mengalahkan B1 (hasil negatif yang tetap dilaporkan); (c) B0-CLS yang jauh lebih rendah dari B0 (0,776 vs 0,835) membuat seluruh perbandingan P3 terhadap B0 tidak adil; solusinya sudah ada (bandingkan ke B0-CLS), tetapi penguji bisa mengatakan "baseline CLS-only dilemahkan". Opsi mitigasi: ekstraksi ulang yang menyimpan juga mean-pooled patch (768-D) saat re-ekstraksi data terkompresi; diputuskan setelah pilot.

---

## 8. Desain projector: yang paling masuk akal (usulan asisten, belum diuji)

**Dasar yang sudah ada:** simulasi sintetis (bukan hasil skripsi) menunjukkan noise per-frame menarik curvature ke ±120°; revisi desain di `docs/02`: projector linear tanpa bias (bias hilang di Δz), inisialisasi identitas.

**Rekomendasi bertingkat** (dari yang paling pasti jalan ke yang paling "membuat sesuatu"):
1. **P-A, kompensasi linear bentuk-tertutup (tanpa pelatihan).** Dari pasangan (source, terkompresi) pada video yang sama di data latih, hitung kovarian selisih embedding (arah yang diubah kompresi) dan kovarian selisih antar-frame source (arah sinyal gerak). Pilih proyeksi yang memutihkan atau membuang arah dengan rasio noise/sinyal tinggi (eigenproblem umum 384×384). Ini analog dengan RCA (Bar-Hillel dkk., JMLR 2005), NAP (Solomonoff dkk., ICASSP 2005), dan WCCN (Hatch dkk., Interspeech 2006) dari pengenalan pembicara. **Keberadaan ketiga referensi sudah diverifikasi; isi, persamaan, dan halaman belum dicek di PDF (`[cek PDF]`), dan analogi ini usulan asisten.** Kelebihan: deterministik, cepat, tak ada risiko gagal training. Kelemahan: hanya statistik orde dua, bisa ikut membuang dimensi yang berguna.
2. **P3, projector terlatih** (BCE + loss konsistensi berpasangan, tanpa kontrastif, inisialisasi identitas). Ini yang menjawab "membuat sesuatu". Input CLS 384-D, 384→384 (atau 384→128) tanpa bias.
3. **P2** = P3 tanpa konsistensi (satu-satunya ablasi), **B1** = tanpa projector tetapi dilatih pada data campuran.

**Pembacaan keputusan:** P3 lebih baik dari B1 hanya jika memenuhi aturan `docs/07` §7. Kalau P-A sudah mencapai hasil yang sama dengan P3, itu temuan yang jujur: "koreksi linear sederhana cukup", dan P3 tidak diklaim lebih unggul.

**Catatan token:** B0-CLS (0,776) vs B0 (0,835) berarti membuang patch token menurunkan AUROC ±0,06 (selisih jauh melampaui simpangan baku seed 0,003). Pilihan input projector (CLS saja vs CLS + mean patch) diputuskan setelah hasil H1 dan matched-CRF; keduanya perlu data yang disimpan saat ekstraksi.

---

## 9. Dataset, watermark, klip MSVD, GPU

- **Tambah dataset?** Tidak untuk proposal. Satu dataset (ComGenVid, dua generator, satu sumber real) cukup untuk proposal asal klaimnya dibatasi ke "pada dataset ini". Tambahan dataset dengan dua sumber real akan memungkinkan real-vs-real floor, tetapi biayanya besar. Masukkan sebagai batasan dan penelitian lanjutan.
- **29 video Sora ber-watermark:** tidak dikeluarkan (mahasiswa menyatakan aman dipakai). **Asal klaim "29 video" belum bisa ditelusuri** (README ComGenVid tidak memuat kata watermark, tidak ada daftar file). Ditandai belum terverifikasi.
- **Klip MSVD bermasalah:** masalah **kecil**: 7 klip dari 5.100 (0,14%; dalam angka MSVD 0,4%), sudah dikeluarkan dengan aturan fisik tetap (durasi < 2,0 s atau FPS < 11,5), ditetapkan sebelum melihat hasil kompresi. Konsistensi dengan paper (12–30 FPS, 2–5 detik, hlm. 5). Hanya 1 dari 7 di test.
- **GPU:** **cukup.** Ekstraksi penuh 5.100 video 1 jam 42 menit di GTX 1650; seluruh inti ±12 jam. Sewa GPU hanya mempercepat ekstraksi beberapa jam, tidak mengubah hasil, dan tidak mempercepat encode (CPU). Tidak disarankan.

---

## 10. Kepatuhan penggunaan AI (Pedoman UI 2025) — wajib dibaca sebelum menulis Bab 1–3

Dari pedoman di zip `Seminar_proposal_rafif` (ringkasan, bukan salinan; lokasi = halaman cetak):
- AI hanya alat bantu kebahasaan, **tidak boleh menggantikan penulis** (§4.1 butir 4, hlm. 29).
- **Dilarang mengunggah TA atau manuskrip yang belum terbit ke platform AI berbobot tertutup** (§4.1 butir 8, hlm. 30). Menempel draf bab ke chat AI termasuk risiko di sini.
- **Wajib mengisi halaman pernyataan penggunaan AI** (§4.1 butir 9); template TA UI 2025 memuatnya.
- **Penggantian penulis dengan AI = pelanggaran berat** (pembatalan karya atau penundaan kelulusan) (§4.4 butir 2, hlm. 32).
- Batasan lebih rinci ditetapkan Fakultas atau program studi (§4.1 butir 1). **Belum diketahui aturan Teknik Komputer FTUI; perlu ditanyakan ke pembimbing.**

**Pembaruan sore 18 Des:** mahasiswa menyatakan pembimbing sendiri yang meminta bantuan AI dan aturan Teknik Komputer FTUI terbaru dari dosen tidak membatasinya, dengan syarat mahasiswa memahami isinya. Pedoman UI di atas tetap berlaku di tingkat universitas; simpan persetujuan pembimbing secara tertulis dan isi pernyataan penggunaan AI dengan jujur.

**Implikasi untuk rencana "Bab 1–3 di chat lain":** prosa bab harus ditulis mahasiswa sendiri. Yang aman dan bermanfaat dari AI: kerangka dan urutan argumen, kritik logika, pengecekan sitasi, penjelasan konsep, dan eksperimen. `docs/05` ditulis oleh Claude; jangan ditempel sebagai teks skripsi. Deklarasi penggunaan AI harus jujur.

---

## 11. Bahan bimbingan (satu halaman, untuk mahasiswa) — versi 18 Des, USANG: digantikan §12 (19 Des)

**Sudah ada (nyata):** ReStraV direproduksi pada ComGenVid: B0 bersih AUROC 0,835 ± 0,003 (5 seed, split tetap berkelompok per YouTube ID); B0-CLS 0,776 ± 0,003. Probe: metadata teknis saja memisahkan kelas pada AUROC 1,000 (FPS + durasi + frame), tetapi B0 tetap 0,81–0,87 pada subset dengan FPS atau resolusi dicocokkan. Pilot H1 berjalan (CRF 0–40, split test, aturan keputusan dikunci sebelum hasil, `docs/07`).

**Yang butuh keputusan dosen:**
1. Arah metode: projector terlatih (P3) dengan pembanding klasik (P-A) dan ablasi tunggal (P2), batas atas hanya di CRF terberat. Cakupan inti vs opsional (bagian 7).
2. Grid CRF: usulan {10, 20, 30, 40} untuk uji, dua CRF untuk latih (dipilih setelah pilot); CRF 23 ≈ pengaturan umum.
3. Dataset: ComGenVid saja, klaim dibatasi (dua generator, satu sumber real, satu codec).
4. Aturan penggunaan AI di Teknik Komputer FTUI; gaya sitasi final (contoh teman memakai numerik [n]); format proposal (Bab 1 Pendahuluan dengan Hipotesis; Bab 2 Landasan dan Studi Pustaka; Bab 3 Metodologi).
5. Judul.

**Peringatan jujur untuk dibawa:** H1 belum terbukti (hasil pilot menyusul); paragraf kebaruan belum bisa ditulis sebelum pencarian literatur yang lebih luas daripada tiga karya yang sudah dibaca (MTOR, Cakiroglu, Michels); baseline B0 (CLS+patch) tidak sebanding dengan projector berbasis CLS sehingga B0-CLS dipakai sebagai pembanding.

## 12. Bahan bimbingan versi 19 Desember 2026 (satu halaman, untuk mahasiswa; menggantikan §11)

> **[Diperbarui malam 19 Des 2026: lihat §13.]** Butir 1 "solusi yang diuji" dan butir 3 (konsistensi nyaris tidak menambah, CI 418 pasangan) direvisi oleh uji blok B di `docs/18` §7; teks di bawah dipertahankan sebagai jejak.

Status: ringkasan hasil nyata dan keputusan yang diminta. Semua usulan di bawah **belum disetujui dosen**; dataset DecepTIV juga usulan.

**1. Yang sudah diukur (nyata; aturan dikunci sebelum hasil, lokasi di dokumen).**
- ComGenVid: ReStraV (B0) AUROC 0,835; metadata teknis saja 1,000 dan CLS satu frame ≈ 0,99 (tampilan memisahkan kelas). H1 (latih bersih, uji terkompresi) tidak konklusif: datar sampai CRF 30, turun −0,039 di CRF 40 (`docs/07`, `HASIL.md` Run 5–6).
- DecepTIV (isi dicocokkan, tiga topik): lintas-generator (Veo3) ReStraV 0,687–0,714, satu frame 0,88; sinyal urutan frame ada (+0,09 saat diacak) (`docs/10`, `docs/11`).
- Setelah semua video disamakan (256 px, 24 fps, 60 frame, H.264): ReStraV yang dilatih bersih turun −0,090 di CRF 35 dan **−0,204 di CRF 45** (dalam-gabungan) (`docs/12`, `docs/14`).
- **Solusi yang diuji:** melatih ReStraV dengan salinan terkompresi memulihkan ≈ +0,12 di CRF 45 (0,631 → 0,751); suku konsistensi ala DCPT hanya menambah +0,0045 di atas itu. ReStraV tetap di bawah satu frame (0,751 vs 0,851) (`docs/14` §7).

**2. Keputusan yang diminta dari dosen.**
1. **Apakah ReStraV tetap metode utama?** Satu frame (DINOv2 CLS) lebih kuat di semua kondisi yang diuji, termasuk CRF 45. Pilihan: (a) ReStraV tetap utama dengan alasan membaca sinyal urutan frame, satu frame sebagai kontrol wajib; (b) detektor tampilan jadi metode utama dan ReStraV pembanding.
2. **Bingkai solusi:** "pelatihan sadar-kompresi (pasangan asli vs H.264)" dengan konsistensi sebagai varian yang diuji; rujukan CAFRL (2608.28685), VINA (2605.21977), DCPT (2604.10102), RPG (2611.14941), lokasi di `docs/13`.
3. **Dataset:** DecepTIV (sudah diunduh sebagian: Real, Hunyuan, Open-Sora, Veo3-T2V) dan konfirmasi di dataset lain (CoCoVideo, perlu permintaan akses) atau generator DecepTIV lain.
4. **Grid CRF:** yang sudah dipakai: 0, 35, 45 (256 px); CRF 23 sebagai pengaturan umum belum diuji.
5. Aturan penggunaan AI di prodi; gaya sitasi; judul.

**3. Peringatan jujur (siap ditanyakan penguji).**
- "Itu augmentasi, bukan metode baru": melatih dengan data terkompresi sudah praktik umum (CAFRL, VINA, RPG). Kontribusi yang bisa dibela: pengaturan (fitur lintasan DINOv2 beku, video AI penuh, CRF bertingkat, kontrol jalan pintas) dan temuan bahwa konsistensi nyaris tidak menambah di atas augmentasi-saja untuk fitur lintasan. Tulis "dalam pencarian kami belum ditemukan", bukan "belum pernah dilakukan"; pencarian literatur lebih luas (Google Scholar, IEEE, ACM, prosiding) belum dilakukan.
- "Kenapa tidak satu frame saja?": satu frame lebih kuat; jawaban harus berasal dari keputusan dosen di nomor 1.
- Semua hasil DecepTIV berstatus **kandidat**: data uji 418 pasangan sudah pernah dilihat, satu generator uji lintas (Veo3), 256 px, CRF 45 sangat berat dan tidak sebanding langsung dengan H1 ComGenVid; CI hanya mengacak pasangan uji (tidak mencakup variasi antar seed). Biaya pada video bersih ≈ −0,02.
- Projector (P3) belum pernah diuji sebagai model terlatih; hasil `docs/09` menunjukkan model yang membaca lintasan CLS mendapat 0,995 karena tampilan, bukan gerak (klaim dicabut).
- Seminar proposal membahas rencana, bukan hasil (menurut mahasiswa); rencana yang koheren: masalah terukur (−0,090 di CRF 35, −0,204 di CRF 45), metode sadar-kompresi, rujukan, pembanding satu frame.
- Bukti independen (literatur, bukan data kita): ReStraV 48–52 AUROC pada AIGVDBench (VAE Rhythm Tabel 2) dan 0,65 vs 0,96 untuk probe linear CLIP (Phantom Tabel 1); protokol keduanya bukan sampling asli ReStraV (`docs/13` §7). Penguji yang membaca literatur 2026 dapat mengangkatnya; relevan untuk keputusan nomor 1.

## 13. Bahan bimbingan versi 19 Desember 2026 (malam; satu halaman; memperbarui §12 dengan paket B)

Status: semua usulan **belum disetujui dosen**; dataset DecepTIV usulan. Angka dari `docs/18` §6–7 dan `HASIL.md` Run 11–12; aturan dikunci sebelum angka.

**1. Bukti utama (uji pada 294 pasangan klip yang tidak dipakai melatih/memilih; CRF 45 tak pernah dilihat; dalam-gabungan Hunyuan + Open-Sora; "terkonfirmasi" = dalam uji kita sendiri, belum di dataset lain).**
- ReStraV dilatih video bersih turun jelas: CRF 0 0,843 → CRF 45 0,639 (**−0,204**, CI rantai [−0,253; −0,158]).
- Melatih dengan salinan terkompresi memulihkan **+0,113** (CI [+0,059; +0,152]); kira-kira +0,10 dari data terkompresi dan +0,01 dari normalisasi gabungan. Level sejalan dengan hasil split lama (docs/14).
- ReStraV tetap **0,099 di bawah satu frame** (CI [−0,171; −0,048]); satu frame juga turun −0,07 dan belum punya solusi kompresi.
- **Tidak terbukti:** suku konsistensi (+0,0014 di atas augmentasi, CI melintasi nol; efek +0,0045 di split lama tidak bereplikasi pasti); rata-rata 24 frame (≈ +0,013); satu frame yang dilatih hanya di CRF 35 (+0,016 di CRF 45, −0,012 di CRF 0).
- Transfer antar-generator (paket A, deskriptif): ReStraV 0,50–0,67, satu frame 0,76–0,82.

**2. Pertanyaan untuk dosen.**
1. Apakah **augmentasi kompresi + evaluasi terkontrol (audit jalan pintas, ketahanan, kontrol satu frame)** memenuhi "membuat sesuatu", atau wajib ada modul/algoritma baru? Kalau wajib, apa yang boleh dikerjakan dalam waktu skripsi, mengingat konsistensi dan projector tidak didukung data?
2. Apakah solusi harus mengungguli satu frame, atau cukup memulihkan ReStraV dengan keterbatasan yang dilaporkan?
3. Apakah hasil negatif yang rancangannya kuat (konsistensi tidak membantu) diterima sebagai temuan?
4. ReStraV tetap metode utama (alasan: sinyal urutan frame) atau detektor tampilan jadi utama dengan ReStraV pembanding?
5. Dataset: DecepTIV cukup untuk seminar proposal, konfirmasi di CoCoVideo/dataset lain menyusul; batas minimum evaluasi yang diharapkan (generator, CRF, metrik, perangkat lunak).
6. Aturan penggunaan AI di prodi, gaya sitasi, judul (sudah ada usulan kerja: evaluasi ketahanan ReStraV terhadap kompresi H.264 dan pengaruh augmentasi kompresi).

**3. Peringatan jujur (siap ditanyakan penguji).**
- "Itu augmentasi, bukan metode baru": benar; melatih dengan data terkompresi praktik umum (CAFRL, VINA, RPG; `docs/13`). Kontribusi yang bisa dibela: pengaturan terkontrol dan temuan terukur (penurunan, pemulihan, konsistensi tidak menambah, ReStraV di bawah satu frame). Jangan menyebut konsistensi atau projector sebagai solusi.
- "Kenapa tidak satu frame saja?": satu frame lebih kuat di semua kondisi; jawaban jujur ada di `docs/08` §12 butir 3 dan keputusan nomor 4 di atas.
- Batas klaim: bukan konfirmasi eksternal; satu dataset (tiga topik), dua generator terbuka, 256 px; ID sumber tidak ada sehingga kebocoran tingkat sumber masih mungkin; hanya 23 rantai/19 blok sebagai unit bootstrap (CI kasar); dua penyimpangan kecil dari pra-registrasi diungkap di `docs/18` §7; lintas-Veo3 tetap eksploratif dan tidak diulang di B.
- Literatur: pencarian baru di arXiv/alphaXiv; "dalam pencarian kami belum ditemukan", bukan "pertama".
- Seminar proposal membahas rencana, bukan hasil; rencana yang koheren: masalah terukur (−0,204 di CRF 45), solusi sadar-kompresi (+0,113), pembanding satu frame, rujukan di `docs/13`.
