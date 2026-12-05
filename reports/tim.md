# Laporan Tim 22 — Sprint 2

## Ringkasan

Kami mengestimasi duty PWM kipas dari jendela audio satu detik. Sprint 2 memakai kembali
sesi primer Sprint 1, membandingkan konfigurasi akhir tiap model, dan menguji seberapa
besar informasi pita di atas 900 Hz membantu prediksi.

CNN dengan pooling yang mempertahankan delapan grup frekuensi mencapai MAE validasi
**3,68 ± 0,40% duty** pada tiga seed. Hasil seluruh jalur dan pengukuran purwarupa
melengkapi perbandingan tim.

## Protokol

Sesi `sesi-20261117-220432` terdiri atas 270 kondisi. Split beku per ulangan memakai
seed 2026. Ada 3.711 jendela latih dan 338 jendela validasi. Statistik normalisasi dihitung
dari latih. CNN, Transfer Learning, Transformer, dan Autoencoder memakai log-mel 64 pita,
sedangkan pembanding non-DL memakai statistik MFCC dan Random Forest. Ketentuan lengkap ada di
[protokol evaluasi](../src/protokol/PROTOKOL.md). Sidik data evaluator adalah
`c70ef6fa3c33a2da1ff7d7050f56af9b`. Evaluasi Sprint 2 memakai validasi.

## Hasil

MAE dihitung dalam persen duty dengan mengalikan MAE PWM dengan 100/255. Untuk tiga seed,
laporkan rerata ± simpangan baku sampel. Sumber hasil per run adalah `results/`.

| Jalur | MAE validasi (% duty), rerata ± sb | Catatan |
|---|---:|---|
| CNN | **3,68 ± 0,40** | [Ablation, tiga seed, dan galat per duty](../models/123450104/catatan.md#sprint-2--ablation-pada-data-primer) |
| Transfer Learning | Menunggu hasil Sprint 2 | — |
| Transformer | Menunggu hasil Sprint 2 | — |
| Autoencoder | Menunggu hasil Sprint 2 | — |
| MFCC + Random Forest | Menunggu hasil Sprint 2 | — |
| Penebak konstan dan ridge | Menunggu hasil terverifikasi | — |

## Analisis

Label sesi adalah duty yang diperintahkan. Dugaan bahwa model membaca dengung elektronik diuji
dengan membatasi pita log-mel hingga 900 Hz. Penurunan akurasi setelah pembatasan menunjukkan bahwa
pita tinggi membawa informasi prediktif. Untuk menguji hubungan dengan putaran bilah diperlukan
pengamatan kecepatan pada duty tetap. Sesi ini juga belum mencakup evaluasi pada kebisingan siang.

Untuk CNN dengan pooling frekuensi, MAE seed 1 naik dari 3,52% ke 7,60% duty saat pita
tinggi dibuang. Pada CNN acuan, MAE naik dari 7,87% ke 8,30% duty. Besarnya pengaruh pita
tinggi berbeda menurut arsitektur.

Kondisi 34 (ulangan 4, PWM 96, pompa 0) tetap di kelompok latih. Puncak spektrumnya
2.000 Hz, dengan 87,82% daya di atas 900 Hz. Pada validasi, galat CNN terbesar menurut
taraf duty juga jatuh pada PWM 96 (MAE 8,01% duty pada kondisi 15 dan 229).

## Rekomendasi

Pemilihan purwarupa menunggu hasil tiga seed, ukuran artefak, dan latensi satu contoh di CPU.
Setelah model dipilih, README merangkum alasan pemilihan dan 3–5 contoh prediksi validasi.

Pada 4 Desember 2026, reproduksi khusus CNN dari ekspor bersih commit `eaacdea`
menghasilkan metrik tiga seed yang sama dan data hash yang cocok. Perintah
`python run_all.py --seeds 1 2 3 --hanya 123450104 --tanpa-baseline` selesai dalam
107,4 detik pada CPU laptop JARVIS dengan lingkungan Python lokal. Reproduksi semua
jalur dari klon bersih menunggu integrasi model Sprint 2.

## Pembagian kerja

| Anggota | NIM | Jalur | Tanggung jawab Sprint 2 |
|---|---|---|---|
| Fabio Banyu Cyto | 123450104 | CNN | Eksperimen CNN, portofolio, Sprint Goal, log, dan laporan tim |
| Qois Olifio | 123450067 | Transfer Learning | Eksperimen TL, protokol, dan verifikasi sidik data |
| Sania Dwi Ayu Lestari | 123450086 | Transformer | Eksperimen Transformer, integrasi, dan tabel komparasi |
| Rahmah Gustriana Deka | 123450102 | Autoencoder dan non-DL | Eksperimen AE dan pembanding, serta purwarupa |

## Purwarupa Inferensi Kartu 26 — 5 Desember 2026

Jalur pembanding non-DL MFCC–Random Forest dengan konfigurasi P0 dipilih
sebagai purwarupa inferensi. Pada evaluasi tiga seed, jalur ini menghasilkan
rata-rata MAE validasi 11,50 PWM, lebih rendah daripada konfigurasi P1
yang menghasilkan rata-rata MAE 31,68 PWM.

Artefak model disimpan pada
`models/123450102/mfcc_rf_p0_seed1.joblib` dengan ukuran 375,69 KB.
Pengukuran pada CPU laptop menghasilkan latensi prediksi rata-rata
112,386 ms dari lima contoh audio berdurasi satu detik.

Lima contoh inferensi diambil dari ulangan validasi 7. Hasil prediksi
berturut-turut untuk PWM aktual 255, 0, 96, 160, dan 224 adalah
255,00; 0,00; 128,00; 158,36; dan 196,20 PWM.
MAE pada lima contoh tersebut sebesar 12,288 PWM.

Model memperkirakan duty PWM kipas berdasarkan karakteristik audio,
bukan mengukur kecepatan putaran kipas secara langsung. Hasil ini merupakan
evaluasi awal pada contoh validasi dan tidak menggantikan evaluasi seluruh
data validasi maupun pengujian akhir.
