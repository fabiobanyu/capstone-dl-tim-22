# Laporan Tim 22 — Sprint 2

## Ringkasan

Kami mengestimasi duty PWM kipas dari jendela audio satu detik. Sprint 2 memakai kembali
sesi primer Sprint 1, membandingkan konfigurasi akhir tiap model, dan menguji seberapa
besar informasi pita di atas 900 Hz membantu prediksi.

Kelima jalur kini punya hasil tiga seed pada validasi yang sama. MAE validasi (% duty, rerata ± sb):
Autoencoder (AE) **2,20 ± 0,33**, Transformer **2,26 ± 0,30**, Transfer Learning (TL)
**2,79 ± 0,28**, CNN dengan pooling delapan grup frekuensi **3,68 ± 0,40**, dan MFCC + Random
Forest (konfigurasi P0) **4,51 ± 0,10**. Selisih AE dan Transformer (0,06 poin) jauh lebih kecil
daripada simpangan baku keduanya, sehingga urutan keduanya tidak bisa dipastikan. Kelima jalur
lebih baik daripada ridge starter (5,89%); Random Forest paling dekat dengannya.

Artefak CNN yang diukur sekitar 47 kali lebih kecil dari TL. Pengukuran latensi CNN dan TL
dilakukan pada mesin berbeda. Random Forest P0 sudah bisa dicoba sebagai purwarupa yang diajukan
di kartu #26 dan sedang dalam review.
Pada pita di atas 900 Hz, galat CNN, TL, dan Random Forest sama-sama naik bila pita itu
dinolkan; Transformer dan AE belum diuji dengan ablation itu.

## Protokol

Sesi `sesi-20261117-220432` terdiri atas 270 kondisi. Split beku per ulangan memakai
seed 2026. Ada 3.711 jendela latih dan 338 jendela validasi (ulangan 7); tiga ulangan uji
(13, 14, 15, total 1.018 jendela) dikunci dan belum dievaluasi. Statistik normalisasi log-mel
untuk jalur DL dihitung dari latih. CNN, Transfer Learning, Transformer, dan Autoencoder memakai log-mel 64 pita,
sedangkan pembanding non-DL memakai statistik MFCC dan Random Forest. Ketentuan lengkap ada di
[protokol evaluasi](../src/protokol/PROTOKOL.md). Sidik data evaluator adalah
`c70ef6fa3c33a2da1ff7d7050f56af9b`. Evaluasi Sprint 2 memakai validasi.

Label adalah duty PWM yang diperintahkan ke kipas (0–255), bukan kecepatan putaran (RPM).
MAE dihitung dalam persen duty dengan mengalikan MAE PWM dengan 100/255. Untuk tiga seed,
tabel melaporkan rerata ± simpangan baku sampel (n − 1).

## Hasil

### Konfigurasi akhir Sprint 2 (tiga seed)

| Jalur | Seed | MAE validasi (% duty), rerata ± sb | R² validasi (pelengkap) | Ukuran model | Latensi CPU (batch 1) | Sumber hasil |
|---|---|---:|---:|---|---|---|
| CNN | 1, 2, 3 | **3,68 ± 0,40** (3,52 / 4,14 / 3,39) | 0,969 ± 0,012 | 23.809 parameter; ONNX 95,3 KiB | 0,058 ms (median) | `results/123450104/sprint-2/pool-frekuensi/seed-{1,2,3}/`; ukuran dan latensi: `models/123450104/ukur_onnx.py` |
| Transfer Learning | 1, 2, 3 | **2,79 ± 0,28** (2,87 / 2,48 / 3,03) | 0,968 ± 0,004 | 1.148.458 parameter; ONNX 4.496,7 KiB | 1,20 ms | `results/123450067/sprint-2/pool-frekuensi/seed-{1,2,3}/`; ukuran dan latensi: `models/123450067/catatan.md` |
| Transformer | 1, 2, 3 | **2,26 ± 0,30** (2,44 / 2,41 / 1,91) | 0,963 ± 0,013 | 72.193 parameter; ONNX 336,4 KiB (bobot terlatih, seed 1) | 0,505 ms | `results/123450086/` (`metrics.json` = seed 1 jalan ulang 5 Des; `seed2/`, `seed3/`; `onnx.json`), PR #36 (sudah di `main`) |
| Autoencoder | 1, 2, 3 | **2,20 ± 0,33** (2,11 / 1,92 / 2,57) | 0,975 ± 0,011 | 1.023.041 parameter saat latih, 510.849 saat inferensi; ONNX 1.997,79 KiB (seed 2) | 0,0576 ms (rerata; median 0,0558 ms) | `results/123450102/metrics_seed{1_baseline,2_final,3_final}.json`, PR #35; ukuran dan latensi: `models/123450102/catatan.md` |
| MFCC + Random Forest (P0) | 1, 2, 3 | **4,51 ± 0,10** (4,45 / 4,63 / 4,45) | 0,878 ± 0,006 | Joblib 375,69 KiB | 26,63 ms (median prediksi); 27,55 ms (WAV, MFCC, prediksi) | `results/baseline/p0_seed{1,2,3}/`, PR #35; pengukuran ulang di JARVIS |

Semua baris di atas memakai split dan sidik data yang sama (validasi ulangan 7, 338 jendela,
`c70ef6fa…`, tanpa data uji), dan MAE dalam persen duty. Latensi CNN dan TL diukur di laptop
yang berbeda dengan cara yang disamakan (ekspor ONNX opset 18, 10 pemanasan, rata-rata 100
inferensi, ONNX Runtime CPU); rasio latensi hanya indikatif. Bobot CNN pada pengukuran itu belum
dilatih, dan waktu ekstraksi log-mel tidak terhitung. Pengukuran AE (opset 17, 100 pemanasan,
1.000 inferensi) juga tidak menyertakan ekstraksi fitur. Transformer diukur dengan bobot
terlatih (opset 18, 10 pemanasan, rerata 100 inferensi, ONNX Runtime CPU); keluaran ONNX
berbeda dari PyTorch paling jauh 2,4e-7, dan ekstraksi log-mel tidak terhitung. Pengukuran awal
Random Forest (112,386 ms) hanya mencakup `model.predict` sesudah fitur dihitung. Pengukuran ulang
memisahkan waktu prediksi dan waktu baca WAV hingga prediksi. Durasi pelatihan per run:
CNN 21,5–24,7 s, TL 192,0–216,3 s, Transformer
115,9–124,8 s, AE 16,3–29,5 s, Random Forest 5,5–8,1 s.

Seed 1 Transformer dijalankan ulang pada 5 Desember dengan kode yang sama dengan seed 2, seed 3,
dan ablation (MAE 6,22 PWM, 2,44% duty). Nilai Sprint 1 (4,41 PWM, 1,73% duty) dibuat dengan
`run.py` versi lama. Catatan Sania menyebut perubahan urutan inisialisasi sebagai alasan
bobot awal bergeser untuk seed yang sama.

Artefak ONNX AE seed 2 diverifikasi pada seluruh 338 jendela validasi. MAE ONNX 4,891984 PWM
dan MAE prediksi tersimpan 4,891985 PWM. Selisih terbesar prediksi keduanya sekitar
0,000031 PWM.

### Pembanding dasar (validasi, tanpa seed)

| Pembanding | MAE validasi (% duty) | R² validasi | Sumber hasil |
|---|---:|---:|---|
| Penebak konstan (rerata latih, 127,923 PWM) | 27,84 | −0,0000 | `python models/123450104/penebak_dasar.py` |
| Penebak konstan (median latih, 128 PWM) | 27,84 | −0,0001 | idem |
| Ridge starter (`src/common/baseline.py`, log-mel diratakan, parameter bawaan) | 5,89 | 0,947 | idem |

Skrip hanya mencetak dan tidak menimpa `results/baseline`. Angka ini batas bawah yang
dibutuhkan untuk menilai model lain; model yang tidak mengalahkan ridge 5,89% perlu dipertanyakan.

### Sprint 1, seed 1 (bukan perbandingan Sprint 2)

Angka berikut satu seed, konfigurasi awal tiap jalur, validasi yang sama. Jangan dibandingkan
langsung dengan tabel tiga seed di atas.

| Jalur | MAE validasi (% duty) | Sumber hasil |
|---|---:|---|
| MFCC + Random Forest | 4,45 | `results/baseline/metrics.json` |
| Transfer Learning | 3,35 | [komparasi Sprint 1](https://github.com/fabiobanyu/capstone-dl-tim-22/blob/7caae61b4b5c04cdbf81eedbbb9cb2685dcb1ac5/reports/hasil_komparasi.md) dan `results/123450067/sprint-2/p0/seed-1/` |
| Transformer | 1,73 (kode Sprint 1; sejak PR #36 masuk `main` pada 5 Des, `results/123450086/metrics.json` berisi jalan ulang seed 1: 2,44) | `data/CATATAN-SESI.md` (tabel hasil Sprint 1) |
| Autoencoder | 2,11 | `results/123450102/metrics_seed1_baseline.json` |
| CNN (acuan `p0`) | 7,86 (catatan CNN) atau 7,87 (`p0`, seed 1, latih ulang Sprint 2) | `models/123450104/catatan.md`; `results/123450104/sprint-2/p0/seed-1/` |

### Ablation seed 1, CNN dan TL

| Varian | CNN (% duty) | TL (% duty) |
|---|---:|---:|
| `p0` (pooling global, dropout 0,2) | 7,87 | 3,35 |
| `p1` (pita di atas 900 Hz dinolkan pada `p0`) | 8,30 | 6,81 |
| `tanpa-dropout` | 7,34 | 2,74 |
| `pool-frekuensi` (konfigurasi akhir) | 3,52 | 2,87 |
| `pool-frekuensi-p1` (pita di atas 900 Hz dinolkan) | 7,60 | 6,42 |

Sumber: `results/123450104/sprint-2/` dan `results/123450067/sprint-2/`, satu seed per varian.
Konfigurasi TL berbeda dari CNN (misalnya TL memakai tiga grup frekuensi, CNN delapan), jadi
kolom tidak menunjukkan perbandingan varian yang identik.

### Ablation seed 1, Transformer, AE, dan Random Forest

Setiap anggota memilih ablation sendiri, jadi baris antarjalur tidak sebanding.

| Jalur | Varian | MAE (% duty) | Catatan |
|---|---|---:|---|
| Transformer | konfigurasi akhir (patch 8x8, posisi frekuensi) | 2,44 | seed 1 jalan ulang 5 Des, kode yang sama dengan ablation |
| Transformer | patch 16x16 | 2,87 | PR #36; +0,43 poin dari akhir |
| Transformer | tanpa positional embedding frekuensi | 2,97 | PR #36; +0,53 poin dari akhir |
| AE | konfigurasi akhir | 2,11 | seed 1 |
| AE | tanpa reconstruction loss | 2,49 | PR #35 |
| AE | dimensi laten 16 (bukan 32) | 2,16 | PR #35; selisih 0,05 poin dari akhir |
| Random Forest | P0 (rerata tiga seed) | 4,51 | `results/baseline/p0_seed*/` |
| Random Forest | P1, pita mel di atas 900 Hz dinolkan (rerata tiga seed) | 12,42 | `results/baseline/p1_seed*/` |

Pada Transformer, kedua ablation menaikkan galat pada seed 1 (sekitar 1,4 dan 1,8 kali simpangan
antarseed 0,30), tetapi urutan keduanya tidak bisa ditentukan: menurut MAE tanpa posisi frekuensi
lebih buruk, menurut RMSE dan R² patch 16x16 lebih buruk. Selisih keduanya (0,10 poin duty) jauh
di bawah simpangan antarseed, dan ablation baru satu seed. Pada AE, selisih
ablation terhadap konfigurasi akhir (0,05 dan 0,38 poin duty) berada dalam simpangan antarseed
(0,33), sehingga tidak ada ablation yang terbukti memburuk atau memperbaiki.

## Analisis

Dugaan bahwa model membaca dengung elektronik diuji dengan membatasi pita log-mel hingga 900 Hz
(44 dari 64 pita mel dinolkan; 20 pita tersisa). Pada seed 1, CNN dengan pooling frekuensi
naik dari 3,52% ke 7,60% duty (sekitar 2,2 kali), dan TL dari 3,35% ke 6,81% (`p0`) serta
2,87% ke 6,42% (`pool-frekuensi`). Pembanding MFCC + Random Forest, dengan pita mel di atas
900 Hz dinolkan sebelum ekstraksi fitur (`ablation p1` di `src/baseline_mfcc.py`), naik dari
4,51% ke 12,42% duty pada rerata tiga seed (sekitar 2,8 kali; setiap seed P1 jauh di atas
P0). Ini menjadi bukti bahwa pita di atas 900 Hz membawa informasi prediktif bagi ketiga
model itu. Penjelasan mekanisme fisiknya (misalnya dengung switching PWM atau suara bilah)
tidak dapat ditentukan dari ablation ini dan memerlukan pengukuran tambahan, yaitu kecepatan
putaran pada duty tetap. Pada CNN acuan, MAE hanya naik dari 7,87% ke 8,30% duty, sehingga
besarnya pengaruh pita tinggi berbeda menurut arsitektur. Hasil CNN dan TL satu seed per
varian, hasil Random Forest tiga seed, dan semuanya belum mencakup evaluasi pada kebisingan
siang. Transformer dan AE memakai ablation lain (tabel di atas) dan belum diuji dengan
pita di atas 900 Hz.

Uji sensitivitas jumlah grup frekuensi pada kepala CNN (seed 1, satu seed per titik) menunjukkan
MAE turun terus saat grup bertambah: 1 grup 7,87; 2 grup 4,83; 4 grup 4,11; 8 grup 3,52; 16 grup
2,19% duty (`models/123450104/catatan.md`). Ini sejalan dengan dugaan bahwa posisi pita membawa
informasi, tetapi belum diuji pada tiga seed. Konfigurasi akhir yang dilaporkan tetap 8 grup;
16 grup lebih baik pada seed 1 dan perlu seed 2 dan 3 sebelum dipertimbangkan sebagai gantinya.

### Galat menurut duty

MAE validasi dalam % duty, dirata-ratakan untuk tiga seed dari prediksi terarsip.

| Duty (PWM) | Jendela | CNN | TL | Transformer | AE | MFCC + RF P0 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 38 | 2,48 | 0,50 | 0,00 | 0,09 | 0,00 |
| 32 | 38 | 3,31 | 1,82 | 1,76 | 1,62 | 18,97 |
| 64 | 37 | 5,23 | 2,39 | 1,24 | 2,33 | 7,89 |
| 96 | 38 | 8,01 | 10,76 | 9,37 | 7,71 | 10,51 |
| 128 | 37 | 2,27 | 1,09 | 0,98 | 0,43 | 0,05 |
| 160 | 38 | 3,65 | 3,18 | 1,81 | 2,71 | 1,26 |
| 192 | 38 | 2,71 | 1,50 | 1,30 | 1,15 | 0,96 |
| 224 | 37 | 2,24 | 1,85 | 1,63 | 2,18 | 0,68 |
| 255 | 37 | 3,21 | 1,95 | 2,12 | 1,49 | 0,02 |

### Galat menurut status pompa

Rerata tiga seed dalam % duty, dari prediksi validasi di repo. Setiap taraf pompa terdiri
atas 169 jendela. Urutan label hasil pemetaan kondisi diperiksa terhadap keluaran pemuat data.

| Jalur | Pompa 0 | Pompa 200 | Kondisi 15 (PWM 96, pompa 0) |
|---|---:|---:|---:|
| CNN | 4,04 | 3,33 | 12,64 |
| Transfer Learning | 3,58 | 2,00 | 19,14 |
| Transformer | 2,75 | 1,76 | 15,84 |
| Autoencoder | 2,41 | 1,98 | 14,39 |
| MFCC + Random Forest (P0) | 7,80 | 1,22 | 20,36 |

Pada ulangan validasi 7, galat semua jalur lebih besar saat pompa 0. Kondisi 15 memberi
galat terbesar pada empat jalur DL. Untuk Random Forest, galat terbesar berasal dari
kondisi 122 (PWM 32, pompa 0) sebesar 37,52% duty. Hasil ini menggambarkan satu ulangan
validasi dan belum mengisolasi pengaruh pompa dari variasi rekaman.

Kondisi 34 (ulangan 4, PWM 96, pompa 0) tetap di kelompok latih. Puncak spektrumnya
2.000 Hz. Estimasi porsi daya di atas 900 Hz tercatat 87,82% pada analisis CNN dan 88,01%
di protokol. Selisih perhitungan belum direkonsiliasi.

## Rekomendasi

Perbandingan berikut memakai latensi model dari pengukuran yang tersedia, dengan perbedaan
mesin dan metode ukur. Ambang ukuran dan latensi B-min tim belum ditetapkan.

| Jalur | Galat (% duty) | Ukuran | Latensi per sampel | Durasi pelatihan |
|---|---:|---:|---:|---:|
| AE | 2,20 ± 0,33 | 1.997,79 KiB | 0,058 ms | 16–30 s |
| Transformer | 2,26 ± 0,30 | 336,4 KiB | 0,505 ms | 116–125 s |
| TL | 2,79 ± 0,28 | 4.496,7 KiB | 1,20 ms | sekitar 202 s |
| CNN | 3,68 ± 0,40 | 95,3 KiB | 0,058 ms | sekitar 23 s |
| MFCC + Random Forest (P0) | 4,51 ± 0,10 | 375,69 KiB | 26,63 ms (median prediksi di JARVIS) | 5,5–8,1 s |

Berdasarkan angka yang ada, AE dan Transformer hampir sama akurat (selisih 0,06 poin duty,
tak terbedakan dari variasi seed). Transformer sekitar 6 kali lebih kecil daripada AE (336,4
KiB lawan 1.997,79 KiB), tetapi sekitar 9 kali lebih lambat (0,505 lawan 0,058 ms). Keduanya lebih
akurat daripada TL (selisih 0,59 dan 0,54 poin duty, lebih besar daripada simpangan baku
masing-masing); AE sekitar 2,3 kali dan Transformer sekitar 13 kali lebih kecil daripada TL,
dan latensi keduanya lebih rendah (indikatif saja, karena diukur di laptop berbeda). CNN paling
kecil (95,3 KiB; sekitar 3,5 kali lebih kecil daripada Transformer dan 21 kali daripada AE) dengan
latensi setara AE, tetapi galatnya sekitar 1,4 sampai 1,5 poin duty lebih tinggi daripada
Transformer dan AE. Random Forest memiliki galat tertinggi dari kelima jalur dan latensi
terpanjang, meskipun ukurannya lebih kecil daripada AE dan TL. Tiga seed pada satu ulangan
validasi tidak cukup untuk uji statistik, dan data uji masih terkunci.

Random Forest P0 merupakan artefak yang telah diajukan di kartu #26. Artefak ini menerima
satu detik WAV dan lebih ringkas daripada AE dan TL. Transformer layak dipertimbangkan
jika prioritaskan akurasi dengan ukuran kecil, setelah artefak terlatih dan latensi seluruh
alur tersedia. Pilihan untuk penggunaan di meja menunggu hasil pengukuran atau review tim.

## Reproduksi dari klon bersih

Ada dua pengujian reproduksi dengan `python run_all.py --seeds 1 2 3` pada data primer yang sama
(`data_hash` `c70ef6fa3c33a2da1ff7d7050f56af9b`, 338 jendela validasi, data uji tetap terkunci):

1. **Uji integrasi di `main` ([tabel hasil komparasi](hasil_komparasi.md), commit `9409e8d`, PR #38, 5 Desember 2026):**
   Memakai `run_all.py` di `main` yang menjalankan pembanding MFCC + Random Forest seed 1 saja dan keempat
   jalur DL masing-masing tiga seed (total 13 pelatihan, tanpa tabel ringkasan otomatis).
2. **Uji klon bersih di JARVIS (5 Desember 2026):**
   Memakai rancangan `run_all.py` yang menjalankan Random Forest P0 tiga seed dan keempat jalur DL tiga seed
   (15 pelatihan dalam **927,0 detik** atau 15 menit 27 detik) di Python 3.14.7, PyTorch 2.14.0+cu126,
   torchvision 0.28.0, scikit-learn 1.9.0, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, dan lulus lima tes protokol.
   Rancangan skrip itu disiapkan di branch sementara dan tidak digabung ke `main`, sedangkan `main` tetap memakai
   `run_all.py` versi 13 pelatihan yang sudah diverifikasi di PR #38.

| Jalur | Arsip eksperimen tim (% duty) | Uji `main` PR #38 (% duty) | Klon bersih JARVIS (% duty) |
|---|---:|---:|---:|
| CNN | 3,68 ± 0,40 | 3,66 ± 0,33 | 3,68 ± 0,40 |
| Transfer Learning | 2,79 ± 0,28 | 2,92 ± 0,33 | 2,65 ± 0,33 |
| Transformer | 2,26 ± 0,30 | 2,26 ± 0,30 | 2,09 ± 0,20 |
| Autoencoder | 2,20 ± 0,33 | 2,17 ± 0,38 | 1,91 ± 0,60 |
| MFCC + Random Forest (P0) | 4,51 ± 0,10 | 4,45 (seed 1 saja) | 4,51 ± 0,10 |

Pada uji klon bersih JARVIS, MAE tiap seed CNN dan Random Forest cocok persis dengan arsip. Pada uji
integrasi di `main` (PR #38), nilai Transformer seed 1–3 cocok persis dengan arsip (6,2210 / 6,1569 /
4,8732 PWM) dan MFCC + RF seed 1 cocok dengan `results/baseline/metrics.json` (11,3530 PWM), sedangkan
CNN, TL, dan AE sedikit berbeda antar-lingkungan. Penyebab selisih belum diisolasi. Berkas hasil asli
tiap anggota di `results/` tetap dipertahankan dan [tabel hasil komparasi](hasil_komparasi.md)
memuat keluaran per seed dari `run_all.py` di `main`.

## Bukti yang masih menunggu

- Transformer (Sania): kedua ablation diulang pada seed 2 dan 3 (rencana di `catatan.md`).
- Latensi semua jalur belum diukur di mesin yang sama.
- Ablation pita di atas 900 Hz untuk Transformer dan AE; sampai ada, bukti pita itu hanya
  mencakup CNN, TL, dan Random Forest.
- Purwarupa Random Forest P0 beserta lima contoh inferensinya sedang ditinjau di kartu #26.
- CNN dengan 16 grup frekuensi (2,19% pada seed 1) belum dijalankan pada seed 2 dan 3.
- Untuk rujukan historis Sprint 1, seed 1 AE tersimpan di `metrics_seed1_baseline.json`.
  Setelah PR #35, berkas `metrics.json` di folder AE berisi seed 3 Sprint 2.

## Pembagian kerja dan artefak

| Anggota | NIM | Jalur | Tanggung jawab Sprint 2 | Artefak yang tersedia |
|---|---|---|---|---|
| Fabio Banyu Cyto | 123450104 | CNN | Eksperimen CNN, portofolio, Sprint Goal, log, dan laporan tim | `models/123450104/` (`run.py`, `catatan.md`, `ukur_onnx.py`, `penebak_dasar.py`), `results/123450104/`, `reports/individu/123450104.md`, `reports/tim.md` |
| Qois Olifio | 123450067 | Transfer Learning | Eksperimen TL, protokol, dan verifikasi sidik data | `models/123450067/`, `results/123450067/` (ablation, tiga seed, ONNX), `src/protokol/`, `data/CATATAN-SESI.md`, `tests/test_protokol.py`, `reports/contoh_wav/` |
| Sania Dwi Ayu Lestari | 123450086 | Transformer | Eksperimen Transformer, integrasi, dan tabel komparasi | `models/123450086/` (`run.py`, `catatan.md`), `results/123450086/` (seed 1, `seed2/`, `seed3/`, dua ablation, `onnx.json`), PR #36 |
| Rahmah Gustriana Deka | 123450102 | Autoencoder dan non-DL | Eksperimen AE dan pembanding, serta purwarupa | `models/123450102/` (`catatan.md`, `ablation1.py`, `ablation2.py`, `export_onnx.py`, `export_mfcc.py`, `inferensi.py`), `results/123450102/`, `results/baseline/p{0,1}_seed{1,2,3}/`, `sprint/sprint-2/123450102.md`, README purwarupa (draf), PR #35 |

## Purwarupa Inferensi Kartu 26 — 5 Desember 2026

Jalur pembanding non-DL MFCC–Random Forest dengan konfigurasi P0 diajukan
sebagai purwarupa inferensi pada kartu #26. Pada evaluasi tiga seed, jalur ini menghasilkan
rata-rata MAE validasi 11,50 PWM, lebih rendah daripada konfigurasi P1
yang menghasilkan rata-rata MAE 31,68 PWM.

Artefak model disimpan pada
`models/123450102/mfcc_rf_p0_seed1.joblib` dengan ukuran 375,69 KiB.
Pengukuran awal pada CPU laptop menghasilkan latensi prediksi rata-rata
112,386 ms dari lima contoh audio berdurasi satu detik. Uji ulang di JARVIS
menghasilkan median 26,63 ms untuk prediksi dan 27,55 ms untuk alur baca WAV,
ekstraksi MFCC, serta prediksi. Model dimuat sebelum pengukuran, memakai scikit-learn
1.9.0 dan pengaturan artefak `n_jobs=-1`, dengan 10 pemanasan dan 10 pengukuran.
Artefak dibuat dengan scikit-learn 1.9.1. Kelima prediksi cocok pada uji ulang.

Lima contoh inferensi diambil dari ulangan validasi 7. Hasil prediksi
berturut-turut untuk PWM aktual 255, 0, 96, 160, dan 224 adalah
255,00; 0,00; 128,00; 158,36; dan 196,20 PWM.
MAE pada lima contoh tersebut sebesar 12,288 PWM.

Model memperkirakan duty PWM kipas berdasarkan karakteristik audio,
bukan mengukur kecepatan putaran kipas secara langsung. Hasil ini merupakan
evaluasi awal pada contoh validasi dan tidak menggantikan evaluasi seluruh
data validasi maupun pengujian akhir.

Dalam persen duty, rerata tiga seed P0 adalah 4,51% dan galat rata-rata lima contoh
adalah 4,82%. Cara menjalankan contoh tercantum di [README](../README.md#purwarupa-inferensi-yang-diajukan--kartu-26).
