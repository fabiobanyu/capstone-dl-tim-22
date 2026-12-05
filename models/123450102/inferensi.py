import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, stft

from src.baseline_mfcc import fitur_mfcc
from src.protokol import data


MODEL_PATH = Path("models/123450102/mfcc_rf_p0_seed1.joblib")


def ekstrak_fitur_wav(path):
    sr, gelombang = wavfile.read(path)
    gelombang = data._normalisasi_gelombang(gelombang)

    if sr != data.SR:
        gelombang = resample_poly(
            gelombang, data.SR, sr
        ).astype(np.float32)

    if len(gelombang) < data.SR:
        raise ValueError("Audio harus berdurasi minimal satu detik.")

    gelombang = gelombang[:data.SR]

    _, _, zxx = stft(
        gelombang,
        fs=data.SR,
        nperseg=data.N_FFT,
        noverlap=data.N_FFT - data.HOP_LENGTH,
        padded=False,
        boundary=None,
    )

    power = np.abs(zxx) ** 2
    mel = data._MEL_FB @ power
    log_mel = 10.0 * np.log10(np.maximum(mel, 1e-10))
    log_mel -= log_mel.max()

    return fitur_mfcc(log_mel[None, :, :], ablation="p0")


def inferensi(path_audio):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    fitur = ekstrak_fitur_wav(path_audio)

    mulai = time.perf_counter()
    prediksi = float(model.predict(fitur)[0])
    latensi_ms = (time.perf_counter() - mulai) * 1000

    prediksi = float(np.clip(prediksi, 0, 255))

    print(f"File audio       : {path_audio}")
    print(f"Prediksi PWM     : {prediksi:.2f}")
    print(f"PWM ternormalisasi: {prediksi / 255:.4f}")
    print(f"Latensi prediksi : {latensi_ms:.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", help="Jalur file WAV kondisi stabil")
    args = parser.parse_args()
    inferensi(args.audio)
