"""Uji unit protokol Tim 22 untuk pemotong audio dan pemisah anti-bocor."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

from src.common import manifest, split
from src.protokol import data


def _buat_wav_sintetis(path: Path, sr: int, durasi_detik: float, freq_hz: float = 440.0) -> None:
    n = int(round(sr * durasi_detik))
    t = np.arange(n, dtype=np.float32) / sr
    gelombang = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    pcm = np.clip(np.round(gelombang * 32767.0), -32768, 32767).astype(np.int16)
    wavfile.write(path, sr, pcm)


def test_konstanta_protokol() -> None:
    assert data.TUGAS == "regresi"
    assert data.SR == 16000
    assert data.N_MELS == 64
    assert data.N_FFT == 1024
    assert data.HOP_LENGTH == 512
    assert data.ULANGAN_UJI == {13, 14, 15}


def test_pemotong_log_mel_buang_transien_dan_sisa() -> None:
    t20 = np.arange(20 * 16000, dtype=np.float32) / 16000.0
    y20 = 0.2 * np.sin(2.0 * np.pi * 500.0 * t20)
    fitur_16k = data._ekstrak_log_mel(y20, 16000)
    assert fitur_16k.shape == (19, 64, 30)
    assert fitur_16k.dtype == np.float32
    assert np.isfinite(fitur_16k).all()
    assert np.allclose(fitur_16k.max(axis=(1, 2)), 0.0, atol=1e-5)

    # Audio 48 kHz selama 19.97 detik -> setelah buang 1 detik awal tersisa 18.97 detik -> 18 segmen.
    t_pendek = np.arange(int(round(19.97 * 48000)), dtype=np.float32) / 48000.0
    y_pendek = 0.2 * np.sin(2.0 * np.pi * 1000.0 * t_pendek)
    fitur_48k = data._ekstrak_log_mel(y_pendek, 48000)
    assert fitur_48k.shape == (18, 64, 30)
    assert np.isfinite(fitur_48k).all()

    with pytest.raises(ValueError):
        data._ekstrak_log_mel(np.zeros(int(1.5 * 16000), dtype=np.float32), 16000)


def test_pembaca_audio_terindeks_lintas_potongan(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _buat_wav_sintetis(audio_dir / "chunk_1.wav", sr=16000, durasi_detik=5.0, freq_hz=400.0)
    _buat_wav_sintetis(audio_dir / "chunk_2.wav", sr=16000, durasi_detik=5.0, freq_hz=400.0)

    df_idx = pd.DataFrame([
        {"berkas": "chunk_1.wav", "t_mulai_host": 1000.0, "sample_rate": 16000, "jumlah_sampel": 5 * 16000},
        {"berkas": "chunk_2.wav", "t_mulai_host": 1005.0, "sample_rate": 16000, "jumlah_sampel": 5 * 16000},
    ])
    path_idx = tmp_path / "audio_index.csv"
    df_idx.to_csv(path_idx, index=False)

    pembaca = data._PembacaAudioTerindeks(audio_dir, path_idx)
    potongan, sr = pembaca.potong_kondisi(1003.0, 1007.0)
    assert sr == 16000
    assert len(potongan) == 4 * 16000


def test_pemisah_ulangan_bebas_irisan_dan_normalisasi_latih_saja(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()

    baris = []
    # Buat 15 ulangan dengan 2 duty (0 dan 255) agar seluruh unit pemisahan 1..15 terwakili.
    no = 1
    for ulangan in range(1, 16):
        for kipas in (0, 255):
            nama = f"kondisi_{no:03d}.wav"
            # Ulangan 7 (val) memakai frekuensi berbeda agar terbukti statistik normalisasi tidak bocor dari val.
            if ulangan == 7:
                freq = 2500.0
            else:
                freq = 300.0 if kipas == 0 else 1200.0
            _buat_wav_sintetis(audio_dir / nama, sr=16000, durasi_detik=3.0, freq_hz=freq)
            baris.append({
                "no": no,
                "ulangan": ulangan,
                "kipas": kipas,
                "pompa": 0,
                "file_audio": f"audio/{nama}",
            })
            no += 1
    pd.DataFrame(baris).to_csv(tmp_path / "label.csv", index=False)

    X_train, y_train, X_val, y_val, X_test, y_test = data.muat(tmp_path)

    # 15 ulangan x 2 kondisi x 2 segmen stabil (3s - 1s transien) = 60 segmen total.
    assert len(X_train) == 11 * 2 * 2
    assert len(X_val) == 1 * 2 * 2
    assert len(X_test) == 3 * 2 * 2
    assert X_train.shape[1:] == (64, 30)
    assert set(np.unique(y_train)).issubset({0.0, 255.0})

    # Verifikasi eksplisit himpunan ulangan bebas irisan.
    non_uji = np.array([u for u in range(1, 16) if u not in data.ULANGAN_UJI])
    idx_tr, idx_va = split.indeks(len(non_uji))
    u_latih = set(non_uji[idx_tr].tolist())
    u_val = set(non_uji[idx_va].tolist())
    u_uji = set(data.ULANGAN_UJI)

    assert u_latih.isdisjoint(u_val)
    assert u_latih.isdisjoint(u_uji)
    assert u_val.isdisjoint(u_uji)
    assert u_val == {7}
    assert u_uji == {13, 14, 15}

    # Verifikasi statistik z-score dihitung murni dari X_train (mean~0 di train, tidak dinormalisasi ulang di val).
    mean_tr = X_train.mean(axis=(0, 2))
    std_tr = X_train.std(axis=(0, 2))
    assert np.allclose(mean_tr, 0.0, atol=1e-4)
    assert np.all(np.isclose(std_tr, 1.0, atol=1e-3) | np.isclose(std_tr, 0.0, atol=1e-4))
    assert float(np.max(np.abs(X_val.mean(axis=(0, 2))))) > 0.5
    assert np.isfinite(X_val).all() and np.isfinite(X_test).all()


def test_protokol_sesi_primer_dan_uji_tertutup() -> None:
    sesi_primer = manifest.AKAR / "data" / "sesi-20261117-220432"
    if not sesi_primer.is_dir():
        pytest.skip("Folder sesi primer belum tersedia di lingkungan ini.")

    df_label = pd.read_csv(sesi_primer / "label.csv")
    assert len(df_label) == 270
    # Pastikan kondisi 34 tetap dipertahankan di kelompok latih.
    baris_34 = df_label[df_label["no"] == 34].iloc[0]
    assert int(baris_34["ulangan"]) == 4
    assert int(baris_34["kipas"]) == 96
    assert int(baris_34["ulangan"]) not in data.ULANGAN_UJI

    # Verifikasi sidik data konsisten dan data uji (--final) belum disentuh.
    assert manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()) == "c70ef6fa3c33a2da1ff7d7050f56af9b"
    assert not list((manifest.AKAR / "results").rglob("pred_test.npy"))
    for p in (manifest.AKAR / "results").rglob("metrics.json"):
        isi = json.loads(p.read_text("utf-8"))
        assert isi.get("n_test", 0) == 0

    X_train, y_train, X_val, y_val, X_test, y_test = data.muat()
    assert X_train.shape == (3711, 64, 30)
    assert X_val.shape == (338, 64, 30)
    assert X_test.shape == (1018, 64, 30)
    assert len(y_train) == 3711 and len(y_val) == 338 and len(y_test) == 1018
    assert np.isfinite(X_train).all() and np.isfinite(X_val).all() and np.isfinite(X_test).all()
