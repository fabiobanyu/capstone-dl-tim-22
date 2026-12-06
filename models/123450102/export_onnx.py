"""Melatih ulang baseline seed 2 dan mengekspor inferensi PWM ke ONNX."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data


class AutoencoderRegresi(nn.Module):
    def __init__(self, jumlah_fitur):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(jumlah_fitur, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, jumlah_fitur),
        )

        self.kepala_regresi = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        laten = self.encoder(x)
        rekonstruksi = self.decoder(laten)
        prediksi = self.kepala_regresi(laten) * 255.0
        return rekonstruksi, prediksi.squeeze(1)


class InferensiPWM(nn.Module):
    """Bagian model yang digunakan untuk inferensi prediksi PWM."""

    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.kepala_regresi = model.kepala_regresi

    def forward(self, x):
        laten = self.encoder(x)
        return self.kepala_regresi(laten).squeeze(1) * 255.0


def main():
    seed = 2
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train, y_train, _, _, _, _ = data.muat()

    X_train = torch.tensor(
        np.asarray(X_train, dtype=np.float32)
    ).reshape(len(X_train), -1)

    y_train = torch.tensor(
        np.asarray(y_train, dtype=np.float32).reshape(-1)
    )

    model = AutoencoderRegresi(X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    loss_rekonstruksi = nn.MSELoss()
    loss_regresi = nn.MSELoss()

    model.train()
    for epoch in range(50):
        for i in range(0, len(X_train), 128):
            xb = X_train[i:i + 128]
            yb = y_train[i:i + 128]

            optimizer.zero_grad()
            hasil_rekonstruksi, prediksi = model(xb)

            loss_ae = loss_rekonstruksi(hasil_rekonstruksi, xb)
            loss_pwm = loss_regresi(prediksi, yb)

            loss = loss_ae + loss_pwm
            loss.backward()
            optimizer.step()

    model.eval()
    torch.save(model.state_dict(), Path(__file__).resolve().parent / 'ae_final_seed2.pth')
    model_inferensi = InferensiPWM(model)
    model_inferensi.eval()

    contoh_input = torch.zeros(1, X_train.shape[1], dtype=torch.float32)

    output = Path(__file__).resolve().parent / "ae_final_seed2.onnx"

    torch.onnx.export(
        model_inferensi,
        contoh_input,
        str(output),
        input_names=["fitur_logmel"],
        output_names=["prediksi_pwm"],
        dynamic_axes={
            "fitur_logmel": {0: "batch"},
            "prediksi_pwm": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    print(f"Model ONNX tersimpan: {output}")
    print(f"Jumlah fitur input: {X_train.shape[1]}")
    print(f"Ukuran ONNX: {output.stat().st_size / 1024:.2f} KiB")


if __name__ == "__main__":
    main()


