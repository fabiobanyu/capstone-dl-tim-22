"""Sensitivitas jumlah grup frekuensi pada CNN (jalur 123450104).

    python models/123450104/cari_grup.py --grup 4 --seed 1

Konfigurasi akhir Sprint 2 (`pool-frekuensi`) memakai 8 grup, dan baru 1 grup (`p0`) yang
dibandingkan dengannya. Skrip ini menguji jumlah grup lain tanpa mengubah ``run.py``: ia
mendaftarkan varian ``grup-N`` (dropout 0,2, tanpa pembatasan pita, semua hal lain sama) ke
``run.VARIAN`` lalu memanggil ``run.main()``, sehingga data, evaluator tim, dan penulisan
``metrics.json`` identik dengan percobaan lain. Hasil ditulis ke
``results/123450104/sprint-2/grup-N/seed-S/``.

Hanya validasi yang dipakai; ``--final`` tidak pernah dipanggil. Tinggi peta fitur sebelum
pooling adalah 16, jadi N harus membagi 16 (1, 2, 4, 8, 16). Uji ini tidak mengubah
konfigurasi akhir yang sudah dilaporkan.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

NIM = "123450104"


def muat_run():
    spec = importlib.util.spec_from_file_location("cnn_run", AKAR / "models" / NIM / "run.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grup", type=int, required=True, choices=[1, 2, 4, 8, 16])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    run = muat_run()
    nama = f"grup-{a.grup}"
    run.VARIAN[nama] = (0.2, a.grup, False)  # (dropout, grup frekuensi, pembatasan pita 900 Hz)
    keluar = AKAR / "results" / NIM / "sprint-2" / nama / f"seed-{a.seed}"
    sys.argv = ["run.py", "--seed", str(a.seed), "--varian", nama, "--out-dir", str(keluar),
                "--perangkat", a.perangkat]
    run.main()


if __name__ == "__main__":
    main()
