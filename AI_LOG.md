# AI\_LOG — Tim 22

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

|Tanggal|Siapa (NIM)|Alat|Untuk apa|Apa yang diubah dari keluarannya|
|-|-|-|-|-|
|2026-11-03|12345678|Copilot|kerangka DataLoader|ganti normalisasi, tambah seed worker|
|2026-10-31|123450104|Codex (OpenAI)|Menyusun draf protokol, status manifest, dan pesan pemuat untuk Sprint 0|Draf disesuaikan dengan kartu kasus; parameter yang belum diketahui dibiarkan terbuka. Belum ditinjau tim/pembimbing.|
|2026-10-31|123450104|Codex (OpenAI)|Memperbaiki pemanggilan baseline dan tabel regresi di run\_all.py|Menggunakan baseline bawaan yang ada; pengujian memakai data buatan hanya untuk memeriksa kode. Belum ditinjau tim.|
|2026-11-05|123450104|Codex (OpenAI)|Menyesuaikan CNN dengan label rasio duty 0–1|Menambahkan validasi skala, keluaran sigmoid, dan memakai normalisasi dari pemuat tim. Masih perlu penyelarasan pemuat data dan pengujian dengan data tim.|
|2026-11-05|123450104|Codex (OpenAI)|Menyesuaikan CNN dengan skala PWM 0–255 sesuai keputusan tim|Target dinormalkan hanya untuk perhitungan loss; prediksi dikembalikan ke 0–255. MAE dikonversi ke persen saat pelaporan.|
|2026-11-05|123450104|Codex (OpenAI)|Mencocokkan hash simulasi, menjalankan CNN dan baseline, dan mencatat hasil|Memakai simulasi generator terbaru dengan hash yang sama seperti baseline tim; hasil hanya untuk simulasi dan belum memakai data fisik.|
|2026-11-04|123450067|Antigravity|Menyeragamkan target regresi ke PWM 0–255, simulator meja.py, dan mitigasi pembacaan data loader|Mengubah target y ke skala PWM 0–255 agar selaras dengan model Autoencoder Rahmah, menambahkan pencocokan audio deterministik via metadata, dan menyusun validasi otomatis periksa\_sesi.py.|
|2026-11-18|123450104|Codex (OpenAI)|Menyiapkan rekaman asli dan menjalankan CNN seed 1|Memverifikasi checksum masukan, menyelaraskan audio dengan waktu label, dan memakai pembagian per ulangan dari protokol.|
|2026-11-05|123450067|Antigravity|Menindaklanjuti ulasan tim di meja.py, PROTOKOL.md, dan perbaikan galat DLL di models/123450067/run.py|Mengunci generator acak daya di meja.py dengan default\_rng(seed), menambahkan rumus konversi MAE persen duty di PROTOKOL.md, dan memindahkan impor torch sebelum src.protokol.data untuk mencegah WinError 1114.|
|2026-11-14|123450067|Antigravity|Mengimplementasikan model pralatih MobileNetV3-Small untuk jalur Transfer Learning di models/123450067/run.py|Membandingkan beberapa derajat unfreezing dan ukuran input, lalu menambahkan interpolasi (96, 96), adaptor Conv2d(1->3)+BatchNorm2d, dan jadwal dua tahap (2 epoch warmup + 8 epoch fine-tuning) serta mencatat hasil ablasi simulasi di catatan.md.|
|2026-11-18|123450067|Antigravity|Mengintegrasikan data primer sesi-20261117-220432 ke data.py, periksa\_sesi.py, MANIFEST.json, dan dokumen sesi|Memisahkan pembacaan potongan audio kontinu 48 kHz lewat audio\_index.csv tanpa mengubah format data/MANIFEST.json starter, memverifikasi SHA-256 dan arus daya.csv, serta mencatat kondisi minor no=1 dan no=256 di CATATAN-SESI.md.|
|2026-11-23|123450104|Codex (OpenAI)|Menyelaraskan hasil CNN dengan PR data tim|Menggunakan pemotongan dan manifest Qois, memilih sesi berdasarkan label di manifest, lalu melatih ulang CNN seed 1.|
|2026-11-27|123450104|Codex (OpenAI)|Menyiapkan pembanding MFCC + Random Forest dan demo Sprint 1|Memakai audio dan split protokol yang sama, memeriksa urutan label serta data\_hash, dan melaporkan MAE validasi dalam persen duty.|
|2026-12-05|123450102|ChatGPT (OpenAI)|Menyusun dua eksperimen ablation, menjalankan evaluasi baseline tiga seed, dan menganalisis MAE validasi|Menyesuaikan skrip dengan arsitektur AE dan pemuat data tim, mempertahankan evaluasi pada data validasi saja, serta memeriksa hasil setiap eksperimen dan konsistensi data\_hash.|
|2026-12-04|123450104|Codex (OpenAI)|Menyiapkan eksperimen CNN Sprint 2 dan menganalisis spektrum|Menggunakan kembali split sesi primer, membatasi pita berdasarkan dukungan filter mel, serta membandingkan dropout dan pooling frekuensi lewat evaluator starter pada validasi.|
|2026-12-04|123450104|Codex (OpenAI)|Menyusun Sprint Goal, panduan reproduksi, dan draf laporan tim|Menyesuaikan perintah dengan isi repo, menyebut batas label PWM, dan membiarkan tabel yang memerlukan hasil anggota lain berstatus menunggu hasil.|
|2026-12-04|123450067|Antigravity|Membekukan protokol Sprint 2 (#24) serta menyempurnakan TL MobileNetV3-Small (#20) dengan ablation, 3 seed, dan ekspor ONNX|Menambah tests/test\_protokol.py serta WAV contoh di reports/contoh\_wav/; menguji 5 varian TL, memilih pool-frekuensi (MAE 3 seed 2.79% +/- 0.28% duty, ONNX 4496.7 KB, latensi 1.20 ms/sampel), dan mendiagnosis galat kondisi 15/34 di models/123450067/catatan.md.|
|2026-12-05|123450102|ChatGPT (OpenAI)|Mengembangkan pembanding non-DL MFCC + Random Forest dengan ablation P0 dan P1 serta evaluasi tiga seed |Menggunakan split dan data primer sesuai protokol Sprint 2, menyimpan prediksi dan metrik validasi setiap seed, serta memverifikasi data\_hash dan memastikan data uji tidak dievaluasi.|



