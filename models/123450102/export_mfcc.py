from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor

from src.baseline_mfcc import muat_fitur


def main():
    X_train, y_train, X_val, y_val = muat_fitur(ablation="p0")

    model = RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=2,
        random_state=1,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    keluaran = Path("models/123450102/mfcc_rf_p0_seed1.joblib")
    joblib.dump(model, keluaran, compress=3)

    print("Model berhasil disimpan:", keluaran)
    print("Jumlah data latih:", len(X_train))
    print("Jumlah fitur:", X_train.shape[1])
    print("Jumlah data validasi:", len(X_val))
    print("Ukuran model (KiB):", round(keluaran.stat().st_size / 1024, 2))


if __name__ == "__main__":
    main()
