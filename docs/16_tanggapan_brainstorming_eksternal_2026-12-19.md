# Tanggapan atas jawaban brainstorming ChatGPT (19 Des 2026, malam)

**Status:** jawaban ChatGPT ditempel mahasiswa; semua isinya adalah **saran AI eksternal, bukan hasil dan bukan keputusan**. Di bawah ini: apa yang sudah saya verifikasi, mana yang sudah ada di data/dokumen kita, mana yang baru, dan mana yang tidak cocok. Tidak ada eksperimen baru yang dijalankan; semua usulan baru butuh pra-registrasi dan izin mahasiswa.

## 1. Verifikasi rujukan yang ChatGPT sebut
| Klaim ChatGPT | Hasil cek | Status |
|---|---|---|
| ReStraV ada di NeurIPS 2025 | OpenAlex: "AI-Generated Video Detection via Perceptual Straightening", 2025, DOI 10.52202/085713-0697 (awalan DOI prosiding NeurIPS) | Paper nyata. **URL prosiding persis yang ChatGPT tulis tidak saya buka**; jangan dikutip dari jawaban itu, pakai daftar_referensi |
| DecepTIV (arXiv 2612.22041) menyatakan kemiripan isi real-fake penting karena model bisa overfit ke semantik adegan | Abstrak hlm. 1; Tabel VI + paragraf "Effect of Content Correlation" hlm. 12 (latih real/fake beda kategori: AUC turun ≈30%) | **Benar** |
| Paper lain dalam ringkasan kita | ChatGPT sendiri bilang belum memeriksanya | Tidak diverifikasi oleh ChatGPT; sudah dibaca di docs/13 |

## 2. Yang ChatGPT usulkan tetapi **sudah ada** di data kita (jangan diulang sebagai "baru")
- **Shuffle setelah penyeragaman:** ChatGPT mengingatkan efek shuffle 0,687 → 0,596 berasal dari sebelum penyeragaman. Sudah diuji ulang setelah penyeragaman: G2′ terpenuhi (docs/11 §8, M2′ − M3′ = +0,130) dan +0,085 pada transfer CRF 35 (docs/12 §6).
- **Penurunan di CRF tinggi, latih CRF 0+35, uji CRF 45 yang tidak dipakai melatih, kontrol satu frame dengan perlakuan sama:** itu persis docs/14 (usulan prioritas 1 ChatGPT = uji kita).
- **Konsistensi hanya sebagai ablasi:** sama dengan kesimpulan docs/14 (+0,0045).
- **Jawaban jujur "kenapa tidak satu frame saja":** sejalan dengan docs/08 §12; bedanya ChatGPT tidak menyebut dua fakta kita: satu frame juga turun −0,082 di CRF 45, dan augmentasi tidak menolongnya (docs/14 §7). Jadi untuk detektor satu frame **belum ada solusi kompresi**; jangan menulis seolah satu frame "sudah beres".
- **Unit bootstrap = pasangan sumber:** sudah begitu (resampling `pair_id`). Dicek 19 Des: test 418 pair_id unik, irisan pair_id train/val/test = 0; di test tiap pair_id punya satu Real + satu video dari tiap generator.

- **"Jalan pintas wadah netral" terlalu kuat:** setelah penyeragaman, metadata lintas-Veo3 masih 0,656 (di atas acak; sisa kemungkinan bitrate/ukuran yang mengikuti isi). Tulis "mengurangi sebagian jalan pintas wadah", bukan "menetralkan" (ChatGPT benar di sini; CLAUDE.md sudah dikoreksi).

## 3. Jawaban atas 8 butir "belum diketahui" ChatGPT (dari data/kode kita)
1. **Sumber yang belum pernah dilihat?** Pemeriksaan 19 Des: pasangan test (418) dan val (397) sudah dilihat/dipakai memilih λ dan C. Tetapi **train resmi memuat 2.183 pasangan (Firefighter 592, Soldier 798, Weather 793) dan semuanya sudah ada di disk; hanya 800 yang dipakai** (diambil acak dengan seed tetap, `buat_manifest_deceptiv.py` baris 59–62). Sisa **1.383 pasangan belum pernah dipakai model atau pemilihan apa pun**, tetapi karena diambil acak, klip bertetangga berasal dari video YouTube yang sama dengan klip train terpakai, jadi sisa itu **bukan uji tak-terlihat untuk model yang sudah ada**. Yang mungkin: membangun split baru **terpisah sumber** hanya dari sisa itu (blok nomor bersambung dengan jarak antar blok), lalu encode 3 CRF dan ekstrak fitur (jam, bukan menit); itu butuh pra-registrasi dan izin mahasiswa, dan tetap satu dataset, tiga topik. Konfirmasi lintas-dataset tetap butuh CoCoVideo atau sejenisnya.
2. **Apakah 418 pasangan independen?** pair_id unik dan tidak lintas split, tetapi klip bernomor berurutan sering berasal dari video YouTube yang sama (audit docs/10 §8: kemiripan 0,557 dalam split vs 0,213 lintas batas), dan nama berkas hanya nomor. Jadi jumlah efektif sumber independen mungkin < 418 dan CI kita **sedikit terlalu optimistis**. Koreksi eksak tidak mungkin tanpa ID sumber, tetapi **bootstrap blok atas nomor klip berurutan** (per topik) bisa memberi uji sensitivitas kasar dari fitur tersimpan (murah; belum dijalankan).
3. **Split/pra-proses/penyetelan sebanding?** Split dan pra-proses sama. Penyetelan **tidak simetris**: regresi logistik satu frame menyetel C pada val (4 nilai); MLP ReStraV memakai hiperparameter upstream tetap (hanya λ disetel). Ini sedikit menguntungkan satu frame; kecil kemungkinan menutup selisih ≈0,1, tetapi harus ditulis.
4. **Cara shuffle:** satu permutasi acak penuh per video (seed dari crc32(nama berkas) ⊕ seed tetap; 4.066 permutasi unik; disimpan), diterapkan di pelatihan dan pengujian model "acak" (dilatih dan diuji pada data acak).
5. **Per generator/topik, variasi antar seed:** per generator ada (dalam_Hunyuan, dalam_OpenSora, lintas_Veo3). **Per topik belum dilaporkan, tetapi bisa**: topik ada di `pair_id`/`path` (Firefighter/Soldier/Weather; test Real: 116/147/155), jadi rincian per topik adalah tambahan deskriptif murah (hati-hati: kelompok kecil, CI lebar). Skor adalah rata-rata 5 seed; AUROC per seed tidak disimpan di `auroc.csv` untuk CI, jadi variasi antar seed untuk DecepTIV belum dilaporkan.
6. **Anggaran latih CRF 0+35:** jumlah langkah optimizer sama (10 epoch, batch 32 pasangan). A0 melatih hanya salinan bersih; A1/A2 menjumlahkan BCE salinan bersih dan CRF 35 dalam tiap langkah (jadi melihat dua kali lipat contoh per langkah). **Perbandingan A1 vs A2 setara anggaran** (A2 hanya menambah suku konsistensi), sehingga kesimpulan "konsistensi +0,0045" tidak terpengaruh; selisih A1 vs A0 mencampur efek data terkompresi dengan efek paparan contoh yang lebih banyak dan **normalisasi yang berbeda** (A0 dari CRF 0 train; A1/A2 dari gabungan CRF 0+35). Belum dipisah.
7. **Apakah pembimbing mensyaratkan algoritma baru?** Belum diketahui; ini pertanyaan untuk bimbingan (docs/08 §12 keputusan 2).
8. Rujukan lain: lihat bagian 1.

## 4. Usulan ChatGPT yang **baru dan murah** (belum dijalankan; kandidat, butuh pra-registrasi)
- **Kontrol multi-frame tanpa urutan (A):** rata-rata/median CLS 24 frame + regresi logistik. Fitur sudah ada (`cls` 4066×24×384 di `deceptiv_seragam_crf*.h5`), hitungan menit. Di ComGenVid rata-rata 24 frame sudah 0,993 (eksploratif, `HASIL.md` Run 6), di DecepTIV belum. Menjawab apakah keunggulan satu frame/ReStraV berasal dari jumlah frame atau urutan. Ini **kontrol**: kemungkinan besar memperkuat baseline tampilan, bukan menyelamatkan ReStraV, jadi ia tidak menjawab "kenapa tidak satu frame saja" sendirian; ia memperjelas apakah urutan atau jumlah frame yang berperan. Catatan: latih Hunyuan-saja hanya 397 pasangan.
- **Transfer antar-generator dalam subset (LOGO versi kecil):** latih Hunyuan → uji Open-Sora dan sebaliknya, selain Veo3. Fitur ada, hitungan menit. Catatan: tiap sumber dalam train hanya punya satu generator (800 pair_id: 397 Hunyuan + 403 Open-Sora), jadi tidak ada kebocoran sumber lintas generator saat latih.
- **Ambang dipilih dari val, laporkan sensitivitas/FPR di test:** murah, sekarang hanya AUROC.
- **Per-seed dan per-generator tabel lengkap:** murah, hanya pelaporan.

## 5. Usulan yang **tidak murah atau berisiko** (jangan dijanjikan)
- **Shuffle parsial (B) dan fitur multi-skala (C) pada fitur ReStraV (CLS+patch):** butuh ekstraksi ulang (fitur h5 hanya menyimpan CLS, bukan token patch; ±1,4 jam per CRF). Dengan CLS-saja bisa dari fitur tersimpan tetapi itu varian yang lebih lemah. Ide C mirip kandidat docs/09 yang **gagal kontrol** di ComGenVid (pembaca lintasan CLS = tampilan); di DecepTIV belum diuji tetapi wajib kontrol tanpa urutan.
- **Projector (D):** ChatGPT sendiri menandai berisiko; sejalan dengan temuan docs/09 (model terlatih atas CLS cenderung membaca tampilan). Belum pernah diuji.
- **Data baru tak terlihat sebagai uji akhir:** satu-satunya jalan nyata = CoCoVideo/dataset lain (akses harus diminta mahasiswa).

## 6. Tambahan dari bacaan saya (ChatGPT tidak menyebut)
- **DecepTIV sendiri menguji re-encode seragam** (libx264 medium CRF 23; "Effect of Video Encoding", hlm. 13, Tabel VII): rata-rata AUC turun 0,042 (TuneTIV-Global), 0,054 (DeMamba), 0,065 (FTCN), 0,108 (Xception), 0,117 (F3Net); penurunan terpusat pada generator I2V. Untuk Xception dan F3Net, model dilatih pada video asli *lebih baik* daripada dilatih ulang pada video re-encode saat diuji pada data re-encode; penulis menafsirkannya sebagai kompresi melemahkan jejak generasi, bukan jalan pintas codec. **Hati-hati:** ini detektor piksel, bukan fitur DINOv2; tidak otomatis bertentangan dengan A1 kita, tetapi penguji bisa menanyakannya. Saya membaca teks hlm. 13, bukan angka Tabel VII sel demi sel (`[cek PDF]`). Pembanding wajar: rilis "encoding-matched DecepTIV" penulis; pengaturan kita berbeda (256 px, CRF 0/35/45).
- Subset kita tidak mengunduh folder perturbasi; protokol 3 paper (15 perturbasi) tidak dijalankan.

## 7. Kalimat yang bisa dipakai di proposal (dengan syarat mahasiswa memahami dan menulis ulang)
- Rumusan masalah ChatGPT ("bagaimana kompresi H.264 memengaruhi ReStraV ... sejauh mana pelatihan dengan video terkompresi mengurangi penurunan dibanding baseline satu frame") **konsisten dengan data**, dengan satu syarat: sebut bahwa baseline satu frame lebih kuat dan belum punya solusi kompresi.
- Hindari klaim di daftar ChatGPT (bagian 5 jawabannya) **ditambah**: jangan menyebut "ReStraV tahan CRF 35" tanpa menyebut ia dilatih pada video terkompresi (docs/12).
- Judul kerja ChatGPT hanya contoh; belum disetujui dosen.
