"""Pembanding dasar untuk tabel tim: penebak konstan dan ridge starter (jalur 123450104).

    python models/123450104/penebak_dasar.py

Menghitung MAE validasi (338 jendela, ulangan 7) dengan data dan split beku tim, lalu
mencetaknya dalam PWM dan persen duty (x 100/255). Skrip ini hanya mencetak: tidak menulis
ke results/ (``python -m src.common.baseline`` akan menimpa results/baseline) dan tidak
memakai data uji.

Yang dihitung:
  * penebak konstan: rerata dan median label latih, tanpa membaca fitur;
  * ridge starter: ``src.common.baseline.ridge`` dengan nilai bawaannya, pada log-mel yang
    diratakan dan distandarkan (jalur ``_rata`` dan ``_standar`` milik starter).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch  # noqa: F401  diimpor lebih dulu, mengikuti urutan di run.py anggota lain

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.common import baseline as bl  # noqa: E402
from src.protokol import data  # noqa: E402


def lapor(nama: str, prediksi, yva: np.ndarray) -> None:
    p = np.asarray(prediksi, dtype=np.float64)
    mae = np.abs(p - yva).mean()
    rmse = np.sqrt(((p - yva) ** 2).mean())
    r2 = 1 - ((p - yva) ** 2).sum() / ((yva - yva.mean()) ** 2).sum()
    print(f"{nama:<30} MAE {mae:.6f} PWM = {mae * 100 / 255:.4f} % duty | RMSE {rmse:.4f} | R2 {r2:.4f}")


def main() -> None:
    Xtr, ytr, Xva, yva, _Xte, _yte = data.muat()  # data uji dimuat protokol, tidak dipakai
    ytr = np.asarray(ytr, dtype=np.float64)
    yva = np.asarray(yva, dtype=np.float64)
    print(f"n_latih {len(ytr)}, n_validasi {len(yva)}")
    lapor(f"konstan: rerata latih {ytr.mean():.3f}", np.full_like(yva, ytr.mean()), yva)
    lapor(f"konstan: median latih {np.median(ytr):.1f}", np.full_like(yva, np.median(ytr)), yva)
    a, b = bl._standar(bl._rata(Xtr), bl._rata(Xva))
    lapor("ridge starter (bawaan)", bl.ridge(a, ytr, b), yva)


if __name__ == "__main__":
    main()
