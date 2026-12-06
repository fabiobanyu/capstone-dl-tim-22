"""Ukur ukuran ONNX dan latensi CPU CNN (jalur 123450104).

    pip install onnx onnxruntime
    python models/123450104/ukur_onnx.py
    python models/123450104/ukur_onnx.py --varian p0 --simpan hasil/cnn_p0.onnx

Yang diukur:
  * jumlah parameter dan ukuran berkas ONNX (KiB),
  * latensi inferensi satu sampel (batch 1, ONNX Runtime CPU): 10 pemanasan, lalu
    ``--ulang`` kali rata-rata ``--iterasi`` inferensi. Dilaporkan tiap ulangan dan mediannya.

Batas: bobot belum dilatih (ukuran dan latensi tidak bergantung pada nilai bobot), masukan
berbentuk [1, 1, 64, 30] sesuai log-mel satu detik protokol tim, dan waktu ekstraksi log-mel
tidak ikut terhitung. Skrip ini tidak membaca data, tidak menulis ke results/, dan tidak
menyentuh data uji.
"""
from __future__ import annotations

import argparse
import importlib.util
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch  # diimpor sebelum modul proyek, mengikuti urutan di run.py anggota lain

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

BENTUK_MASUKAN = (1, 1, 64, 30)  # [batch, kanal, pita mel, frame]


def muat_run():
    spec = importlib.util.spec_from_file_location("cnn_run", AKAR / "models" / "123450104" / "run.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def main() -> None:
    run = muat_run()
    ap = argparse.ArgumentParser()
    ap.add_argument("--varian", choices=run.VARIAN, default=run.VARIAN_AKHIR)
    ap.add_argument("--iterasi", type=int, default=100)
    ap.add_argument("--ulang", type=int, default=5)
    ap.add_argument("--simpan", type=Path, help="simpan berkas ONNX di sini (bawaan: berkas sementara)")
    a = ap.parse_args()

    import onnxruntime as ort

    torch.manual_seed(1)
    dropout, grup, _ = run.VARIAN[a.varian]
    model = run.CNNRegresi(dropout=dropout, grup_frekuensi=grup).eval()
    n_param = sum(p.numel() for p in model.parameters())
    x = np.random.default_rng(1).standard_normal(BENTUK_MASUKAN).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        jalur = (a.simpan or Path(tmp) / f"cnn_{a.varian}.onnx").resolve()
        jalur.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(model, (torch.from_numpy(x),), str(jalur), input_names=["log_mel"],
                          output_names=["pwm_rasio"], opset_version=18, dynamo=False)
        ukuran_kb = jalur.stat().st_size / 1024
        sesi = ort.InferenceSession(str(jalur), providers=["CPUExecutionProvider"])
        masukan = {sesi.get_inputs()[0].name: x}
        selisih = float(np.abs(model(torch.from_numpy(x)).detach().numpy() - sesi.run(None, masukan)[0]).max())
        hasil = []
        for _ in range(a.ulang):
            for _ in range(10):
                sesi.run(None, masukan)
            t0 = time.perf_counter()
            for _ in range(a.iterasi):
                sesi.run(None, masukan)
            hasil.append((time.perf_counter() - t0) * 1000 / a.iterasi)

    print(f"varian            : {a.varian}")
    print(f"parameter         : {n_param:,}")
    print(f"ukuran ONNX       : {ukuran_kb:.1f} KiB")
    print(f"selisih maks torch vs ONNX: {selisih:.2e}")
    print("latensi (ms/sampel): " + ", ".join(f"{h:.3f}" for h in hasil) + f" | median {statistics.median(hasil):.3f}")
    print(f"lingkungan        : Python {platform.python_version()}, torch {torch.__version__}, "
          f"onnxruntime {ort.__version__}, {platform.processor()}, {torch.get_num_threads()} thread torch")


if __name__ == "__main__":
    main()
