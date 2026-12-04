# Laporan Tim 22 — Sprint 2

## Ringkasan

Kami mengestimasi duty PWM kipas dari jendela audio satu detik. Sprint 2 memakai kembali
sesi primer Sprint 1, membandingkan konfigurasi akhir tiap model, dan menguji seberapa
besar informasi pita di atas 900 Hz membantu prediksi.

Hasil tiga seed yang sudah ada: CNN dengan pooling yang mempertahankan delapan grup frekuensi
mencapai MAE validasi **3,68 ± 0,40% duty**, dan Transfer Learning (TL) **2,79 ± 0,28% duty**.
CNN sekitar 47 kali lebih kecil dan sekitar 21 kali lebih cepat per sampel daripada TL.
Transformer, Autoencoder, dan MFCC + Random Forest baru punya hasil satu seed dari Sprint 1;
angka Sprint 2 mereka masih menunggu bukti.

## Protokol

Sesi `sesi-20261117-220432` terdiri atas 270 kondisi. Split beku per ulangan memakai
seed 2026. Ada 3.711 jendela latih dan 338 jendela validasi (ulangan 7); tiga ulangan uji
(13, 14, 15; 1.018 jendela) dikunci dan belum dievaluasi. Statistik normalisasi dihitung
dari latih. CNN, Transfer Learning, Transformer, dan Autoencoder memakai log-mel 64 pita,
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
| CNN | 1, 2, 3 | **3,68 ± 0,40** (3,52 / 4,14 / 3,39) | 0,969 ± 0,012 | 23.809 parameter; ONNX 95,3 KB | 0,058 ms (median) | `results/123450104/sprint-2/pool-frekuensi/seed-{1,2,3}/`; ukuran dan latensi: `models/123450104/ukur_onnx.py` |
| Transfer Learning | 1, 2, 3 | **2,79 ± 0,28** (2,87 / 2,48 / 3,03) | 0,968 ± 0,004 | 1.148.458 parameter; ONNX 4.496,7 KB | 1,20 ms | `results/123450067/sprint-2/pool-frekuensi/seed-{1,2,3}/`; ukuran dan latensi: `models/123450067/catatan.md` |
| Transformer | — | Menunggu bukti Sprint 2 | Menunggu bukti | Sekitar 73 ribu parameter (perkiraan di catatan, belum diukur) | Menunggu bukti | — |
| Autoencoder | — | Menunggu bukti Sprint 2 | Menunggu bukti | Menunggu bukti | Menunggu bukti | — |
| MFCC + Random Forest | — | Menunggu bukti Sprint 2 | Menunggu bukti | Menunggu bukti | Menunggu bukti | — |

Semua baris di atas memakai split dan sidik data yang sama (validasi ulangan 7, 338 jendela,
`c70ef6fa…`), dan MAE dalam persen duty. Latensi CNN dan TL diukur di laptop yang berbeda
dengan cara yang disamakan (ekspor ONNX opset 18, 10 pemanasan, rata-rata 100 inferensi,
ONNX Runtime CPU); rasio latensi hanya indikatif. Bobot CNN pada pengukuran itu belum dilatih,
dan waktu ekstraksi log-mel tidak terhitung. Durasi pelatihan per run: CNN 21,5–24,7 s, TL
192,0–216,3 s.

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
| Transfer Learning | 3,35 | `reports/hasil_komparasi.md`; nilai sama pada `results/123450067/sprint-2/p0/seed-1/` |
| Transformer | 1,73 | `results/123450086/metrics.json` |
| Autoencoder | 2,11 | `results/123450102/metrics.json` |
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

## Analisis

Dugaan bahwa model membaca dengung elektronik diuji dengan membatasi pita log-mel hingga 900 Hz
(44 dari 64 pita mel dinolkan; 20 pita tersisa). Pada seed 1, CNN dengan pooling frekuensi
naik dari 3,52% ke 7,60% duty (sekitar 2,2 kali), dan TL dari 3,35% ke 6,81% (`p0`) serta
2,87% ke 6,42% (`pool-frekuensi`). Ini menjadi bukti bahwa pita di atas 900 Hz membawa informasi
prediktif bagi model-model ini. Penjelasan mekanisme fisiknya (misalnya dengung switching PWM
atau suara bilah) tidak dapat ditentukan dari ablation ini dan memerlukan pengukuran tambahan,
yaitu kecepatan putaran pada duty tetap. Pada CNN acuan, MAE hanya naik dari 7,87% ke 8,30% duty,
sehingga besarnya pengaruh pita tinggi berbeda menurut arsitektur. Hasil ini satu seed per varian
dan belum mencakup evaluasi pada kebisingan siang.

Uji sensitivitas jumlah grup frekuensi pada kepala CNN (seed 1, satu seed per titik) menunjukkan
MAE turun terus saat grup bertambah: 1 grup 7,87; 2 grup 4,83; 4 grup 4,11; 8 grup 3,52; 16 grup
2,19% duty (`models/123450104/catatan.md`). Ini sejalan dengan dugaan bahwa posisi pita membawa
informasi, tetapi belum diuji pada tiga seed. Konfigurasi akhir yang dilaporkan tetap 8 grup;
16 grup lebih baik pada seed 1 dan perlu seed 2 dan 3 sebelum dipertimbangkan sebagai gantinya.

Kondisi 34 (ulangan 4, PWM 96, pompa 0) tetap di kelompok latih. Puncak spektrumnya
2.000 Hz, dengan 87,82% daya di atas 900 Hz. Pada validasi, galat CNN terbesar menurut
taraf duty jatuh pada PWM 96 (MAE 8,01% duty, rerata tiga seed). Menurut catatan Qois,
kondisi 15 (ulangan 7, PWM 96, pompa 0) adalah sumber galat tunggal terbesar bagi semua model
tim; angka per modelnya belum saya reproduksi dari berkas. Selisih 88,01% (`PROTOKOL.md` dan
`data/CATATAN-SESI.md`) dengan 87,82% (catatan CNN dan TL) untuk porsi daya kondisi 34 belum
direkonsiliasi.

## Rekomendasi

Pemilihan purwarupa belum bisa ditutup karena Transformer dan Autoencoder belum punya hasil
tiga seed, ukuran artefak, dan latensi. Dari dua jalur yang sudah lengkap, kompromi yang tampak:

| | Galat (% duty) | Ukuran ONNX | Latensi per sampel | Durasi pelatihan |
|---|---:|---:|---:|---:|
| CNN | 3,68 ± 0,40 | 95,3 KB | 0,058 ms | sekitar 23 s |
| TL | 2,79 ± 0,28 | 4.496,7 KB | 1,20 ms | sekitar 202 s |

TL lebih akurat 0,89 poin persentase duty. Selisih itu lebih besar daripada simpangan baku
kedua jalur, tetapi tiga seed pada satu ulangan validasi tidak cukup untuk uji statistik.
CNN sekitar 47 kali lebih kecil dan sekitar 21 kali lebih cepat. Mana yang lebih layak sebagai
purwarupa bergantung pada ambang ukuran dan latensi B-min tim; catatan Qois menyebut TL wajar
dipangkas bila B-min mengutamakan ukuran ringkas, tanpa angka ambang. Keputusan akhir diambil
tim (pemilik purwarupa: Rahmah) setelah Transformer dan Autoencoder masuk. Setelah model
dipilih, README merangkum alasan pemilihan dan 3–5 contoh prediksi validasi.

Pada 4 Desember 2026, reproduksi khusus CNN dari ekspor bersih commit `eaacdea`
menghasilkan metrik tiga seed yang sama dan data hash yang cocok. Perintah
`python run_all.py --seeds 1 2 3 --hanya 123450104 --tanpa-baseline` selesai dalam
107,4 detik pada CPU laptop JARVIS dengan lingkungan Python lokal. Reproduksi semua
jalur dari klon bersih menunggu integrasi model Sprint 2.

## Bukti yang masih menunggu

- Transformer (Sania), Autoencoder (Rahmah), dan MFCC + Random Forest (Rahmah): tiga seed
  Sprint 2, ukuran model, dan latensi CPU.
- `models/123450086/catatan.md` masih menulis "belum ada angka hasil pada data tim", padahal
  `results/123450086/metrics.json` berisi 1,73% duty (seed 1). Keduanya dicantumkan di atas;
  catatan perlu diperbarui oleh Sania.
- `data/CATATAN-SESI.md` (tabel hasil Sprint 1) masih menulis 8,536732 PWM (3,35% duty) untuk
  `results/123450067/metrics.json`, padahal berkas itu sekarang berisi luaran seed 3
  `pool-frekuensi` (7,71986 PWM, 3,03% duty), sesuai `models/123450067/catatan.md`. Nilai 3,35%
  kini ada di `results/123450067/sprint-2/p0/seed-1/`. Baris tabel itu perlu diperbarui oleh Qois.
- Optimizer CNN (Adam, lr 0,001, weight decay 0,0001) belum punya alasan tertulis, dan
  pencarian hyperparameter CNN belum dicatat.
- Latensi CNN dan TL belum diukur di mesin yang sama.

## Pembagian kerja dan artefak

| Anggota | NIM | Jalur | Tanggung jawab Sprint 2 | Artefak yang tersedia |
|---|---|---|---|---|
| Fabio Banyu Cyto | 123450104 | CNN | Eksperimen CNN, portofolio, Sprint Goal, log, dan laporan tim | `models/123450104/` (`run.py`, `catatan.md`, `ukur_onnx.py`, `penebak_dasar.py`), `results/123450104/`, `reports/individu/123450104.md`, `reports/tim.md` |
| Qois Olifio | 123450067 | Transfer Learning | Eksperimen TL, protokol, dan verifikasi sidik data | `models/123450067/`, `results/123450067/` (ablation, tiga seed, ONNX), `src/protokol/`, `data/CATATAN-SESI.md`, `tests/test_protokol.py`, `reports/contoh_wav/` |
| Sania Dwi Ayu Lestari | 123450086 | Transformer | Eksperimen Transformer, integrasi, dan tabel komparasi | `models/123450086/catatan.md`, `results/123450086/metrics.json` (Sprint 1, seed 1) |
| Rahmah Gustriana Deka | 123450102 | Autoencoder dan non-DL | Eksperimen AE dan pembanding, serta purwarupa | `models/123450102/catatan.md`, `results/123450102/metrics.json` (Sprint 1, seed 1) |
