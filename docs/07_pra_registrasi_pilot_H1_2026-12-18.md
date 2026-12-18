# Pra-registrasi pilot H1 (ditulis SEBELUM ada hasil kompresi)

**Ditulis:** 18 Desember 2026, sebelum satu pun fitur video terkompresi diekstrak. Status: **usulan asisten, disetujui mahasiswa untuk dijalankan sebagai pilot; belum dikonfirmasi dosen.** Tujuan dokumen ini: aturan keputusan ditetapkan di muka supaya hasil tidak ditafsirkan sesuka hati sesudahnya. Kalau aturan ini diubah setelah ada hasil, perubahannya harus dicatat di bagian "Perubahan" di bawah, lengkap dengan alasannya.

## 1. Pertanyaan
H1 (docs/00 §8A.4): semakin tinggi CRF H.264, semakin turun AUROC ReStraV (B0) pada video real vs AI, dan gap mean curvature real–AI menyempit.

## 2. Data
- ComGenVid, **split tetap v2** (`eksperimen/restrav_reproduksi/split/comgenvid_split_v2.csv`): split sama dengan v1 (60/20/20, MSVD dikelompokkan per YouTube ID), ditambah kolom `dipakai`.
- **Dikeluarkan dari semua analisis** (aturan fisik, ditetapkan sebelum melihat hasil): durasi < 2,0 s (jendela 2 s ReStraV tidak penuh) atau FPS < 11,5 (24 frame dalam 2 s pasti memuat frame berulang karena 23/2 = 11,5). Hanya klip MSVD yang terkena.
- **Tidak dikeluarkan:** 29 video Sora ber-watermark (daftarnya belum ditemukan; dicatat sebagai batasan).
- Pilot memakai **split test saja** (video yang tidak dipakai melatih B0).

## 3. Perlakuan kompresi
- Satu kali re-encode dari file ComGenVid asli, `libx264`, preset `medium`, `-pix_fmt yuv420p`, tanpa audio, **resolusi dan FPS asli dipertahankan** (`-fps_mode passthrough`), hanya CRF yang berbeda. Versi ffmpeg dan x264 dicatat di log.
- Grid pilot: **CRF 10, 20, 30, 40.** CRF 0 hanya dipakai sebagai pemeriksaan pipeline (tidak dianalisis sebagai kondisi uji): fitur CRF 0 harus hampir sama dengan fitur source. Jika tidak, analisis dihentikan dan pipeline diperbaiki lebih dulu.
- Setiap file keluaran diverifikasi: ada, dapat dibuka, jumlah paket video sama dengan sumber. Bitrate keluaran per kelas per CRF dicatat dan dilaporkan.

## 4. Model dan skor
- **B0 = ReStraV asli (21 fitur dari CLS + patch) yang dilatih pada video source** (protokol bersih Run 2, 5 seed, tanpa video yang dikeluarkan). Model tidak dilatih ulang untuk tiap CRF.
- Skor tiap video = rata-rata P(AI) = 1 − P(real) atas 5 seed. **Kelas positif = AI-generated.**
- Threshold τ untuk metrik non-AUROC dipilih di validation source, lalu **tidak diubah** di CRF lain.

## 5. Statistik
- Metrik utama: **AUROC**, dibandingkan terhadap source pada video test yang sama (berpasangan).
- **Bootstrap berpasangan, 2.000 resampel**, unit = video. Resampel dilakukan **di dalam tiap sumber** (MSVD, Sora, VEO3); klip MSVD diresampel **per kelompok YouTube ID** (bukan per klip) agar klip bersaudara tidak dihitung independen. Selang 95% dengan persentil 2,5 dan 97,5.
- Δ(q) = AUROC(CRF q) − AUROC(source).

## 6. Aturan keputusan H1
Ambang praktis **δ = 0,03 AUROC** (dipilih karena kira-kira 3× simpangan baku antar-seed 0,004 dan lebih besar dari setengah lebar selang bootstrap yang diperkirakan; angka ini ditetapkan sebelum melihat hasil).
- **H1 didukung** jika pada CRF terberat (40) batas atas CI 95% Δ < −δ **dan** Δ makin negatif seiring CRF naik (tidak harus ketat monoton; satu pelanggaran di antara CRF 10/20/30 yang berada di dalam CI dianggap tidak melanggar).
- **H1 tidak didukung (B0 stabil)** jika CI 95% Δ(40) seluruhnya berada di dalam (−δ, +δ).
- **Lainnya: tidak konklusif**; dilaporkan apa adanya.
- **Pendukung (deskriptif, tidak menentukan keputusan):** (a) gap mean curvature real–AI per CRF dengan CI bootstrap; (b) mean curvature real vs AI per CRF; (c) bitrate keluaran per kelas; (d) analisis per sumber (MSVD vs Sora, MSVD vs VEO3).
- Prediksi "curvature real naik lebih cepat" diuji deskriptif saja, karena bitrate sumber MSVD jauh lebih tinggi daripada Sora sehingga penurunan kualitas akibat CRF yang sama memang tidak sama besar (perancu yang harus dilaporkan).

## 7. Aturan keputusan tahap berikutnya (disimpan di sini agar seragam; belum dijalankan)
- **Metode M lebih baik dari pembanding R** (mis. P3 vs B1) jika CI 95% bootstrap berpasangan Δ(M−R) rata-rata atas CRF {30, 40} berada seluruhnya di atas 0 dan titik tengahnya ≥ +0,02.
- **Tidak merugikan source:** batas bawah CI 95% Δ(M−B0) pada source > −0,02.
- Batas atas (model dilatih dan diuji pada CRF yang sama) hanya pada CRF terberat.

## 8. Batasan yang diketahui sebelum eksperimen
- Metadata teknis saja (FPS + durasi + jumlah frame) memisahkan real dari AI dengan AUROC 1,000 pada split test (hasil nyata, 18 Des 2026). Dataset punya jalan pintas teknis; Δ(q) mengukur efek kompresi pada **video yang sama**, tetapi tidak membuktikan bahwa B0 memakai jejak generatif.
- Pilot hanya satu codec (libx264), dua generator, satu sumber real.

## Perubahan setelah pra-registrasi
Semua perubahan di bawah dibuat **sebelum** fitur satu pun video terkompresi (CRF 10–40) diekstrak, berdasarkan uji pipeline 12 video (4 per sumber) pada CRF 0 dan 20.

1. **(18 Des 2026) `-copyts` wajib.** Tanpa opsi ini ffmpeg menggeser waktu frame pertama ke 0; beberapa klip MSVD punya `start_time` > 0 (contoh: 0,066 s pada klip 15 fps), sehingga sampler ReStraV yang berbasis waktu memilih jendela yang bergeser satu frame. Dengan `-copyts`, 10 dari 12 video di CRF 0 menghasilkan 21 fitur identik persis dengan source (Sora dan VEO3 identik semua).
2. **(18 Des 2026) Sisa selisih nol-kompresi.** Pada 2 klip MSVD (59,94 fps, VFR) CRF 0 masih menggeser satu dari 24 frame terpilih, karena waktu frame di hasil encode berbeda ±0,7 ms dari source dan satu target jatuh persis di batas frame. Ini sifat bawaan sampler berbasis waktu, bukan efek kompresi. Konsekuensi: **CRF 0 dijalankan pada seluruh split test** sebagai kontrol pipeline yang terukur, dengan Δ(0) = AUROC(CRF 0) − AUROC(source).
3. **Aturan rujukan bersyarat (ditetapkan sekarang):** jika CI 95% Δ(0) tidak seluruhnya berada di dalam (−0,01, +0,01), maka **rujukan semua Δ(q) diganti dari source menjadi CRF 0** (semua hasil encode memakai garis waktu yang sama, sehingga derau penjadwalan frame hilang dari perbandingan antar-CRF). Jika tidak, rujukan tetap source sesuai bagian 5–6.
4. **Urutan menjalankan:** CRF 0, 40, 20, 30, 10 (kontrol dulu, lalu yang terberat). Urutan ini tidak memengaruhi aturan keputusan.

5. **(18 Des 2026, ±11.10, sebelum fitur CRF 40 ada) Arah curvature pada source berlawanan dengan premis paper.** Hasil nyata pada split test (1.019 video, skrip `eval_h1.py`, 2.000 resampel): mean curvature `mu_t` real **100,05°** vs AI **94,14°**, gap (real − AI) **+5,91° [+4,91; +6,92]**. Paper ReStraV (arXiv v4, hlm. 5) menyatakan video alami punya μθ lebih rendah. Varians curvature `var_t`: real 47,8 vs AI 43,5 (sesuai arah paper: real lebih tinggi). Konsekuensi untuk §6:
   - Prediksi deskriptif "curvature real naik lebih cepat" **dicabut** (tidak koheren dengan arah ini; derau per-frame menarik curvature ke ±120° menurut simulasi sintetis, sehingga kelas yang awalnya lebih rendah, yaitu AI, justru diprediksi naik lebih banyak dan gap bertanda +  menyempit).
   - Definisi baru, **hanya deskriptif dan tidak menentukan keputusan**: gap = rata-rata `mu_t` real − AI (bertanda). "Menyempit" berarti |gap| turun dari source ke CRF tinggi, dilaporkan dengan CI bootstrap. Prediksi arah ke 120° diuji sebagai hipotesis, bukan harapan.
   - Penjelasan arah terbalik (misalnya kualitas rendah klip MSVD yang sudah berderau) adalah **hipotesis**, belum diuji. Michels dkk. (arXiv 2607.00948v2, hlm. 4–5) juga menemukan arah distance yang berlawanan dengan paper (AI jarak lebih rendah dari real).
6. **(18 Des 2026) Aturan monotonik diselaraskan dengan kode.** §6 menyatakan: tidak harus ketat monoton; satu pelanggaran di antara CRF 10/20/30 yang berada di dalam CI tidak melanggar. Kode `eval_h1.py` sekarang: monotonik terpenuhi jika **paling banyak satu** kenaikan titik AUROC antar CRF berurutan (10→20→30→40) **dan** tidak ada kenaikan yang CI selisihnya seluruhnya > 0. Ini hanya syarat tambahan untuk "H1 didukung"; tidak mengubah ambang δ.
7. **(18 Des 2026) Catatan metrik non-utama.** `bal_acc` di `eval_h1.py` memakai suara mayoritas atas 5 seed dengan τ per seed dari val source, bukan skor rata-rata dengan satu τ seperti tertulis di §4. Tidak memengaruhi keputusan H1 (yang memakai AUROC dari skor rata-rata).

## 9. Rencana cadangan menurut hasil (ditulis 18 Des 2026, SEBELUM fitur terkompresi diekstrak)

Ditulis di muka supaya pergeseran kerangka skripsi setelah melihat hasil tidak dianggap penyesuaian sesudah fakta. **Prior dari literatur (fakta):** Cakiroglu dkk. (arXiv 2606.31004v2, Tabel A13, hlm. 32) menemukan re-encode H.264 CRF 23 pada FPS asli nyaris tidak menggeser false-positive rate ReStraV pada klip real (0,04 → 0,03); yang menggesernya adalah resample ke 8 fps. Itu FPR di threshold tetap, bukan AUROC, dan CRF 40 jauh lebih berat, jadi hasil "tidak didukung" atau "tidak konklusif" realistis.

| Hasil pilot (aturan §6) | Konsekuensi untuk skripsi |
|---|---|
| **H1 didukung** | Motivasi projector berdiri. Lanjut ke cakupan inti (`docs/08` §7): data latih terkompresi di 2 CRF, B1, P3, P2, batas atas di CRF terberat. |
| **Tidak konklusif** karena CI lebar | Jalankan **satu kali** pengulangan pada split val + test gabungan (±2.037 video; AUROC tidak memakai τ, jadi val aman dipakai untuk analisis ini; B0 tidak dilatih pada val). Aturan keputusan tidak berubah. Hasil keputusan akhir dari pengulangan ini; keduanya dilaporkan. |
| **Tidak didukung** (CI Δ(40) di dalam (−0,03; +0,03)) | Jalankan **satu perpanjangan terdaftar**: CRF 46 dan 51 (test-only, ditandai eksploratif). Tidak ada perpanjangan lain. Jika masih stabil: B0 dilaporkan sebagai **tahan terhadap CRF yang diuji** pada dataset ini (hasil negatif terukur), motivasi projector sebagai "perbaikan penurunan" **tidak diklaim**. Kerangka skripsi bergeser ke: (i) karakterisasi ketahanan berpasangan ReStraV terhadap CRF bertingkat, dengan bitrate per kelas dan audit jalan pintas dataset (metadata AUROC 1,000; subset terkontrol); (ii) projector diuji tetap sebagai usulan, dilaporkan sebagai tidak perlu bila B0 sudah stabil. Judul dan hipotesis disesuaikan dan dilaporkan ke dosen, bukan disamarkan. |

Catatan teknis bootstrap: kolom `group` pada split berisi YouTube ID untuk MSVD (269 kelompok dari 339 klip test) dan satu kelompok per video untuk Sora (340) dan VEO3 (340), sesuai §5.

Skrip evaluasi: `eksperimen/restrav_reproduksi/eval_h1.py` (rata-rata skor 5 seed; irisan video test di semua kondisi, jumlah yang terbuang dilaporkan; bootstrap berpasangan 2.000×, seed acak 12345 tetap; menerapkan §6 dan Perubahan 3 secara otomatis). Indeks fitur mean curvature `mu_t` = 17 (urutan: d1–d7, θ1–θ6, mu_d, mn_d, mx_d, var_d, mu_t, mn_t, mx_t, var_t).


## 10. Hasil pilot (ditulis 18 Des 2026, setelah evaluasi; aturan di atas tidak diubah)

`eval_h1.py` dijalankan sekali pada 1.019 video test (irisan penuh, terbuang 0). **Δ(CRF 40) = −0,0390, CI95 [−0,0585; −0,0202] → TIDAK KONKLUSIF** (batas atas CI tidak di bawah −0,03; CI tidak di dalam ±0,03). Monotonik terpenuhi. Δ(0) = 0,0000 (kontrol pipeline lulus; rujukan = source). AUROC datar sampai CRF 30 (|Δ| ≤ 0,005), turun hanya di CRF 40. Tabel lengkap dan pola deskriptif di `eksperimen/restrav_reproduksi/HASIL.md` (Run 5). Sesuai §9: langkah berikutnya satu pengulangan pada val + test gabungan; belum dijalankan.

Catatan keterbukaan: eval_h1.py gagal sekali saat mencetak karakter Δ ke konsol Windows (cp1252) setelah bootstrap selesai; dijalankan ulang dengan `PYTHONIOENCODING=utf-8`. Tidak ada perubahan aturan atau kode analisis; bootstrap deterministik (seed 12345).

**Tambahan keterbukaan (18 Des 2026, sebelum fitur val ada):**
- *Cap waktu:* aturan §6 dan skrip ada di commit `705909e` (2026-12-18 11:22:18 +0700); fitur CRF 40 pertama dibuat 13:32 (mtime `h1_crf40.h5`). Aturan jelas lebih dulu.
- *Monotonik:* daftar cek di keluaran dimulai dari CRF 10→20. Selisih rujukan→CRF 10 (+0,0018) juga kenaikan titik; dengan itu jumlah kenaikan = 1, tetap dalam batas (≤ 1) dan tidak signifikan, jadi `mono_ok` tetap terpenuhi.
- *Val tidak ikut memilih model:* `train_b0.py` memakai val hanya untuk τ (`pilih_tau`); jumlah epoch tetap, tanpa early stopping atau pemilihan checkpoint berdasarkan val. Maka AUROC pada val tidak bias oleh pemilihan model (justifikasi §9 berlaku). `bal_acc` pada val memakai τ yang dipilih dari val sendiri, jadi optimistik dan bukan metrik keputusan.
- *Cabang yang belum diatur di §9, ditulis sekarang sebelum fitur val ada:* jika pengulangan val+test gabungan juga **tidak konklusif**, keputusan tetap "tidak konklusif" dan dilaporkan sebagai **"penurunan di CRF 40 jelas secara statistik (CI di bawah 0), tetapi besarnya relatif terhadap margin 0,03 tidak dapat dipastikan"**. Tidak ada pengulangan ketiga atau perubahan δ. Aturan §9 untuk "didukung"/"tidak didukung" berlaku bila pengulangan memenuhinya. Perkiraan sebelum data: penggabungan val+test menggandakan n sehingga setengah-lebar CI sekitar 0,019 → 0,0135; "didukung" butuh Δ gabungan ≲ −0,0435; kemungkinan terbesar tetap tidak konklusif.
- *Aturan teknis pengulangan:* keluaran encode val ke `D:\Skripsi\data\reenc_val\` (bukan `reenc\`, karena `reencode.py` melanjutkan dari log di folder tujuan), fitur `h1val_crfNN.h5`; perubahan `eval_h1.py` dibatasi pada pemilihan data (split ∈ {val, test}) dan di-commit sebelum fitur val ada.
