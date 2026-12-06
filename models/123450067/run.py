"""Model Transfer Learning (MobileNetV3-Small) untuk regresi nilai PWM kipas.

    python models/123450067/run.py --seed 1
    python models/123450067/run.py --seed 1 --varian p1
    python models/123450067/run.py --seed 1 --final  # sprint terakhir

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
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name     # 123450067
JALUR = "tl"                                   # Transfer learning

UKURAN_INPUT = (96, 96)
BATCH = 32
EPOCH_WARMUP = 2
EPOCH_FINETUNE = 8
LR_KEPALA = 1e-3
LR_BACKBONE = 5e-4
WEIGHT_DECAY = 1e-4

VARIAN_AKHIR = "pool-frekuensi"
# (dropout, grup_frekuensi pada keluaran features, potong pita > 900 Hz)
VARIAN = {
    "p0": (0.2, 1, False),
    "p1": (0.2, 1, True),
    "tanpa-dropout": (0.0, 1, False),
    "pool-frekuensi": (0.2, 3, False),
    "pool-frekuensi-p1": (0.2, 3, True),
}


class TransferLearningRegresi(nn.Module):
    """Backbone MobileNetV3-Small pralatih dengan adaptor 1-kanal dan kepala regresi."""

    def __init__(self, dropout: float = 0.2, grup_frekuensi: int = 1) -> None:
        super().__init__()
        if grup_frekuensi not in (1, 3):
            raise ValueError(f"grup_frekuensi harus 1 atau 3, didapat {grup_frekuensi}")
        self.grup_frekuensi = grup_frekuensi
        self.adaptor = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
        )
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.features = backbone.features
        in_fitur = backbone.classifier[0].in_features * grup_frekuensi
        self.kepala = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_fitur, 128),
            nn.Hardswish(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.interpolate(x, size=UKURAN_INPUT, mode="bilinear", align_corners=False)
        x = self.adaptor(x)
        x = self.features(x)
        # Rata-ratakan sumbu waktu (dan frekuensi bila grup_frekuensi=1) agar ekspor ONNX stabil.
        x = x.mean(dim=(2, 3)) if self.grup_frekuensi == 1 else x.mean(dim=3)
        return self.kepala(x).squeeze(1)


def siapkan_fitur(X: np.ndarray) -> np.ndarray:
    """Pastikan bentuk masukan log-mel adalah [N, 1, 64, waktu] tanpa NaN/Inf."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 3:
        X = X[:, None, :, :]
    if X.ndim != 4 or X.shape[1] != 1 or X.shape[2] != 64 or X.shape[3] < 4:
        raise ValueError(f"X harus berbentuk [N, 64, waktu] atau [N, 1, 64, waktu], didapat {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("Fitur masukan mengandung nilai NaN atau Inf.")
    return X


def batasi_pita_mel(X: np.ndarray) -> np.ndarray:
    """Nolkan pita mel yang menerima energi dari frekuensi di atas 900 Hz."""
    frekuensi = np.fft.rfftfreq(data.N_FFT, d=1.0 / data.SR)
    pita_tinggi = np.any(data._MEL_FB[:, frekuensi > 900.0] > 0, axis=1)
    hasil = X.copy()
    hasil[:, :, pita_tinggi, :] = 0.0
    return hasil


def _jalankan_epoch(
    model: TransferLearningRegresi,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    beku_backbone: bool = False,
) -> float:
    """Jalankan satu epoch pelatihan dan kembalikan rata-rata MSE terstandar."""
    model.train()
    if beku_backbone:
        # Jaga statistik BatchNorm pralatih tetap stabil saat bobot backbone dibekukan.
        model.features.eval()

    total_loss = 0.0
    total_sampel = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += float(loss.item()) * len(xb)
        total_sampel += len(xb)
    return total_loss / max(total_sampel, 1)


def _prediksi_batch(model: TransferLearningRegresi, X: np.ndarray, y_mean: float, y_std: float) -> np.ndarray:
    """Hitung prediksi batch dan kembalikan ke skala PWM 0.0 s.d. 255.0."""
    model.eval()
    loader = DataLoader(torch.from_numpy(X), batch_size=64)
    with torch.no_grad():
        z = np.concatenate([model(xb).numpy() for xb in loader])
    return np.clip(z * y_std + y_mean, 0.0, 255.0).astype(np.float32)


def _ukur_onnx(model: TransferLearningRegresi, contoh: np.ndarray, path_onnx: Path) -> None:
    """Ekspor model ke ONNX, lalu ukur ukuran berkas dan latensi CPU satu sampel."""
    import onnxruntime as ort

    path_onnx.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    x_contoh = torch.from_numpy(contoh[:1])
    torch.onnx.export(
        model,
        (x_contoh,),
        str(path_onnx),
        input_names=["log_mel"],
        output_names=["pwm_z"],
        opset_version=18,
        dynamo=False,
    )
    ukuran_kb = path_onnx.stat().st_size / 1024.0
    sesi = ort.InferenceSession(str(path_onnx), providers=["CPUExecutionProvider"])
    masukan = {sesi.get_inputs()[0].name: contoh[:1]}
    for _ in range(10):
        sesi.run(None, masukan)
    t_mulai = time.perf_counter()
    for _ in range(100):
        sesi.run(None, masukan)
    latensi_ms = (time.perf_counter() - t_mulai) * 1000.0 / 100.0
    print(f"[{NIM}] ONNX tersimpan di {path_onnx} ({ukuran_kb:.1f} KiB, latensi {latensi_ms:.2f} ms/sampel)", flush=True)


def latih_dan_prediksi(
    seed: int,
    final: bool,
    varian: str = VARIAN_AKHIR,
    path_onnx: Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Kembalikan (pred_val, pred_test|None) dalam rentang target PWM 0.0 s.d. 255.0."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dropout, grup_frekuensi, potong_pita = VARIAN[varian]
    Xtr, ytr, Xva, _, Xte, _ = data.muat()

    Xtr = siapkan_fitur(Xtr)
    Xva = siapkan_fitur(Xva)
    if potong_pita:
        Xtr = batasi_pita_mel(Xtr)
        Xva = batasi_pita_mel(Xva)

    ytr = np.asarray(ytr, dtype=np.float32).reshape(-1)
    if len(Xtr) == 0 or len(Xva) == 0 or len(ytr) != len(Xtr):
        raise ValueError("Data latih/validasi kosong atau jumlah label latih tidak cocok.")
    if not np.isfinite(ytr).all() or np.any((ytr < 0.0) | (ytr > 255.0)):
        raise ValueError("Label latih harus berada pada rentang PWM 0.0 s.d. 255.0.")

    y_mean = float(ytr.mean())
    y_std = float(max(ytr.std(), 1e-6))
    ytr_z = ((ytr - y_mean) / y_std).astype(np.float32)

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr_z)),
        batch_size=BATCH,
        shuffle=True,
        generator=gen,
    )

    model = TransferLearningRegresi(dropout=dropout, grup_frekuensi=grup_frekuensi)
    n_param = sum(p.numel() for p in model.parameters())
    print(
        f"[{NIM}] MobileNetV3-Small TL varian={varian} (dropout={dropout}, grup_f={grup_frekuensi}, "
        f"potong_900Hz={potong_pita}), {n_param:,} parameter",
        flush=True,
    )

    # Tahap 1: pemanasan adaptor dan kepala regresi sementara backbone dibekukan.
    for p in model.features.parameters():
        p.requires_grad = False
    opt_warmup = torch.optim.AdamW(
        [{"params": list(model.adaptor.parameters()) + list(model.kepala.parameters()), "lr": LR_KEPALA}],
        weight_decay=WEIGHT_DECAY,
    )
    for ep in range(EPOCH_WARMUP):
        loss_ep = _jalankan_epoch(model, loader, opt_warmup, beku_backbone=True)
        print(f"  warmup   {ep + 1:2d}/{EPOCH_WARMUP}  loss {loss_ep:.4f}", flush=True)

    # Tahap 2: buka seluruh backbone dengan learning rate bertingkat.
    for p in model.features.parameters():
        p.requires_grad = True
    opt_ft = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": LR_BACKBONE},
            {"params": list(model.adaptor.parameters()) + list(model.kepala.parameters()), "lr": LR_KEPALA},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    jadwal = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=EPOCH_FINETUNE * len(loader))
    for ep in range(EPOCH_FINETUNE):
        loss_ep = _jalankan_epoch(model, loader, opt_ft, scheduler=jadwal, beku_backbone=False)
        print(f"  finetune {ep + 1:2d}/{EPOCH_FINETUNE}  loss {loss_ep:.4f}", flush=True)

    if path_onnx is not None:
        _ukur_onnx(model, Xva, path_onnx)

    pred_val = _prediksi_batch(model, Xva, y_mean, y_std)
    pred_test = None
    if final:
        if Xte is None:
            raise ValueError("Data uji tidak tersedia untuk --final.")
        Xte = siapkan_fitur(Xte)
        if len(Xte) == 0:
            raise ValueError("Data uji kosong.")
        if potong_pita:
            Xte = batasi_pita_mel(Xte)
        pred_test = _prediksi_batch(model, Xte, y_mean, y_std)

    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--varian", choices=VARIAN, default=VARIAN_AKHIR)
    ap.add_argument("--out-dir", type=Path, help="folder hasil alternatif untuk menyimpan tiap percobaan")
    ap.add_argument("--ekspor-onnx", type=Path, default=None, help="simpan model ONNX dan ukur latensi CPU")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final, a.varian, a.ekspor_onnx)
    durasi = time.time() - t0

    out = a.out_dir or AKAR / "results" / NIM
    if a.out_dir is None and a.varian != VARIAN_AKHIR:
        out = out / "sprint-2" / a.varian / f"seed-{a.seed}"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [
        sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
        "--out", str(out / "metrics.json"),
    ]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
