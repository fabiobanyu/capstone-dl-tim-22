"""CNN untuk regresi duty PWM dari log-mel 64 pita.

    python models/123450104/run.py --seed 1
    python models/123450104/run.py --seed 1 --varian p1

Sprint 2 memakai validasi. Data uji hanya dievaluasi oleh Penjaga Data.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = "123450104"
VARIAN_AKHIR = "pool-frekuensi"
# (dropout, jumlah grup pooling frekuensi, pembatasan pita ke 900 Hz)
VARIAN = {
    "p0": (0.2, 1, False),
    "p1": (0.2, 1, True),
    "tanpa-dropout": (0.0, 1, False),
    "pool-frekuensi": (0.2, 8, False),
    "pool-frekuensi-p1": (0.2, 8, True),
}


class CNNRegresi(nn.Module):
    def __init__(self, dropout: float = 0.2, grup_frekuensi: int = 1):
        super().__init__()
        self.fitur = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((grup_frekuensi, 1)), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(64 * grup_frekuensi, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.fitur(x).squeeze(1)


def siapkan_fitur(X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 3:
        X = X[:, None, :, :]
    if X.ndim != 4 or X.shape[1] != 1 or X.shape[2] != 64 or X.shape[3] < 4:
        raise ValueError("X harus berbentuk [N, 64, waktu] atau [N, 1, 64, waktu], waktu >= 4")
    if not np.isfinite(X).all():
        raise ValueError("Fitur mengandung nilai tidak valid")
    return X


def batasi_pita_mel(X: np.ndarray) -> np.ndarray:
    """Nolkan pita yang menerima daya dari frekuensi di atas 900 Hz."""
    frekuensi = np.fft.rfftfreq(data.N_FFT, d=1 / data.SR)
    pita_tinggi = np.any(data._MEL_FB[:, frekuensi > 900] > 0, axis=1)
    hasil = X.copy()
    hasil[:, :, pita_tinggi, :] = 0.0
    return hasil


def latih_dan_prediksi(seed: int, final: bool, varian: str = VARIAN_AKHIR):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dropout, grup_frekuensi, potong_pita = VARIAN[varian]
    Xtr, ytr, Xva, _, Xte, _ = data.muat()
    Xtr, Xva = siapkan_fitur(Xtr), siapkan_fitur(Xva)
    if potong_pita:
        Xtr, Xva = batasi_pita_mel(Xtr), batasi_pita_mel(Xva)
    ytr = np.asarray(ytr, dtype=np.float32).reshape(-1)
    if len(Xtr) == 0 or len(Xva) == 0 or len(ytr) != len(Xtr):
        raise ValueError("Data latih/validasi kosong atau jumlah label latih tidak cocok")
    if not np.isfinite(ytr).all() or np.any((ytr < 0) | (ytr > 255)):
        raise ValueError("Label latih harus berupa PWM dalam rentang 0–255")
    # Pemuat data tim menormalisasi fitur menggunakan statistik data latih.
    dataset = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    batches = DataLoader(dataset, batch_size=32, shuffle=True)
    model = CNNRegresi(dropout=dropout, grup_frekuensi=grup_frekuensi)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    for _ in range(10):
        model.train()
        for x, y in batches:
            optimizer.zero_grad()
            # Latih pada rasio 0–1 untuk stabilitas; keluaran publik tetap PWM 0–255.
            loss = nn.functional.mse_loss(model(x), y / 255.0)
            loss.backward()
            optimizer.step()

    def prediksi(X):
        model.eval()
        loader = DataLoader(torch.from_numpy(X), batch_size=32)
        with torch.no_grad():
            return (255.0 * np.concatenate([model(x).numpy() for x in loader])).astype(np.float32)

    val = prediksi(Xva)
    if final:
        if Xte is None:
            raise ValueError("Data uji tidak tersedia untuk --final")
        Xte = siapkan_fitur(Xte)
        if len(Xte) == 0:
            raise ValueError("Data uji kosong")
        if potong_pita:
            Xte = batasi_pita_mel(Xte)
        return val, prediksi(Xte)
    return val, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="evaluasi uji hanya pada sprint terakhir")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--varian", choices=VARIAN, default=VARIAN_AKHIR)
    ap.add_argument("--out-dir", type=Path, help="folder hasil alternatif untuk menyimpan tiap percobaan")
    args = ap.parse_args()
    mulai = time.time()
    val, test = latih_dan_prediksi(args.seed, args.final, args.varian)
    durasi = time.time() - mulai
    out = args.out_dir or AKAR / "results" / NIM
    if args.out_dir is None and args.varian != VARIAN_AKHIR:
        out = out / "sprint-2" / args.varian / f"seed-{args.seed}"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", val)
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", "cnn",
                "--seed", str(args.seed), "--pred-val", str(out / "pred_val.npy"),
                "--durasi", f"{durasi:.1f}", "--perangkat", args.perangkat,
                "--out", str(out / "metrics.json")]
    if test is not None:
        np.save(out / "pred_test.npy", test)
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
