"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...]

Menjalankan pembanding MFCC tim dan ``models/<nim>/run.py`` setiap anggota untuk tiap seed,
lalu menulis tabel per seed dan ringkasan validasi ke ``reports/hasil_komparasi.md``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


def baca_hasil(jalur: Path, seed: int) -> dict:
    hasil = json.loads(jalur.read_text(encoding="utf-8"))
    if hasil["seed"] != seed:
        raise ValueError(f"{jalur}: seed {hasil['seed']}, seharusnya {seed}")
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    a = ap.parse_args()

    ringkas: dict[str, list[dict]] = {}
    if not a.tanpa_baseline:
        ringkas["baseline"] = []
        for seed in a.seeds:
            jalankan([sys.executable, "-m", "src.baseline_mfcc", "--seed", str(seed)])
            jalur = AKAR / "results" / "baseline" / f"p0_seed{seed}" / "metrics.json"
            ringkas["baseline"].append(baca_hasil(jalur, seed))
    anggota = sorted(p for p in (AKAR / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                     and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya))
    for m in anggota:
        for s in a.seeds:
            perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
            if a.final and s == a.seeds[-1]:
                perintah.append("--final")
            jalankan(perintah)
            hasil = baca_hasil(AKAR / "results" / m.name / "metrics.json", s)
            ringkas.setdefault(m.name, []).append(hasil)

    sidik = {(h["data_hash"], h["n_val"]) for daftar in ringkas.values() for h in daftar}
    if len(sidik) != 1:
        raise ValueError(f"Komparasi memerlukan hasil pada satu data_hash dan ukuran validasi: {sidik}")
    data_hash, n_val = sidik.pop()

    from src.protokol import data

    regresi = data.TUGAS == "regresi"
    kolom = ("val_mae", "val_rmse", "test_mae") if regresi else ("val_acc", "val_macro_f1", "test_acc")
    if regresi:
        baris = [
            "| NIM | Model | seed | MAE val (% duty) | MAE val (PWM) | RMSE val (PWM) | MAE uji (PWM) | durasi (s) | perangkat |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    else:
        baris = [
            f"| NIM | Model | seed | {kolom[0]} | {kolom[1]} | {kolom[2]} | durasi (s) | perangkat |",
            "|---|---|---|---|---|---|---|---|",
        ]

    def baris_hasil(nim: str, h: dict) -> str:
        mt = h["metrik"]
        angka = [f"{mt[k]:.4f}" if k in mt else "—" for k in kolom]
        if regresi:
            angka.insert(0, f"{mt['val_mae'] / 255 * 100:.2f}" if "val_mae" in mt else "—")
        return (f"| {nim} | {h.get('model', '')} | {h['seed']} | "
                f"{' | '.join(angka)} | {h.get('durasi_detik', 0):.0f} | {h.get('perangkat', '')} |")

    for nim, daftar in ringkas.items():
        for h in daftar:
            baris.append(baris_hasil(nim, h))
    utama, satuan, faktor = ("val_mae", "MAE validasi (% duty)", 100 / 255) if regresi else (
        "val_acc", "Akurasi validasi", 1
    )
    ringkasan = [
        "",
        "## Ringkasan validasi",
        "",
        f"| NIM | Model | Jumlah seed | Rerata {satuan} | Simpangan baku sampel |",
        "|---|---|---:|---:|---:|",
    ]
    for nim, daftar in ringkas.items():
        nilai = [h["metrik"][utama] * faktor for h in daftar]
        simpangan = f"{stdev(nilai):.4f}" if len(nilai) > 1 else "—"
        ringkasan.append(f"| {nim} | {daftar[0]['model']} | {len(nilai)} | {mean(nilai):.4f} | {simpangan} |")
    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    header = f"# Hasil komparasi (dibangkitkan run_all.py)\n\nData hash: `{data_hash}` · {n_val} jendela validasi.\n\n"
    out.write_text(header + "\n".join(baris + ringkasan) + "\n", encoding="utf-8")
    print("tabel komparasi:", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
