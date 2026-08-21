"""
forecasting.py
---------------
Core Component 2: Machine Learning / Predictive Analytics.

Implements:
  1. RandomForestRegressor  -> baseline congestion-level regression
  2. LSTM (PyTorch)         -> sequence forecasting of future traffic volume
  3. GRU  (PyTorch)         -> alternative recurrent forecaster (lighter/faster)

Both recurrent models forecast the next N hours of traffic volume per
junction from the preceding window of historical readings, matching the
proposal's "regression and time series forecasting (LSTM / GRU)" requirement.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import joblib

from data_acquisition import load_historical_data

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

WINDOW = 24        # hours of history used to predict ahead
HORIZON = 6         # hours forecast ahead


# ======================================================================
# 1. Regression baseline (fast, interpretable, good for the dashboard)
# ======================================================================
def build_regression_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["hour"] = d["datetime"].dt.hour
    d["dow"] = d["datetime"].dt.dayofweek
    d["month"] = d["datetime"].dt.month
    d = pd.get_dummies(d, columns=["weather_main"], prefix="w")
    return d


def train_regression_model(df: pd.DataFrame):
    d = build_regression_features(df)
    feature_cols = [c for c in d.columns if c not in
                     ("vehicle_count", "datetime")]
    X, y = d[feature_cols], d["vehicle_count"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, max_depth=10,
                                   min_samples_leaf=3, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    joblib.dump({"model": model, "feature_cols": feature_cols},
                MODELS_DIR / "regression_model.joblib")
    return model, {"mae": mae, "r2": r2}


# ======================================================================
# 2. Recurrent forecasters (LSTM / GRU) via PyTorch
# ======================================================================
class SeqForecaster(nn.Module):
    def __init__(self, cell="lstm", input_size=1, hidden_size=64,
                 num_layers=2, horizon=HORIZON):
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        return self.head(last)


def make_sequences(series: np.ndarray, window=WINDOW, horizon=HORIZON):
    X, y = [], []
    for i in range(len(series) - window - horizon + 1):
        X.append(series[i:i + window])
        y.append(series[i + window:i + window + horizon])
    return np.array(X), np.array(y)


def train_sequence_model(df: pd.DataFrame, junction_id: int, cell="lstm",
                          epochs=15, batch_size=64, lr=1e-3, device="cpu"):
    series_df = (df[df.junction_id == junction_id]
                 .sort_values("datetime")["vehicle_count"].values
                 .astype("float32").reshape(-1, 1))

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series_df).flatten()

    X, y = make_sequences(scaled, WINDOW, HORIZON)
    split = int(len(X) * 0.85)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    def to_tensor(a):
        return torch.tensor(a, dtype=torch.float32).unsqueeze(-1)

    Xtr, ytr = to_tensor(X_train), torch.tensor(y_train, dtype=torch.float32)
    Xval, yval = to_tensor(X_val), torch.tensor(y_val, dtype=torch.float32)

    model = SeqForecaster(cell=cell).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    n = len(Xtr)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_pred = model(Xval.to(device))
                val_loss = loss_fn(val_pred, yval.to(device)).item()
            print(f"[{cell.upper()} junction {junction_id}] "
                  f"epoch {epoch+1}/{epochs} train_mse={total_loss/n:.4f} "
                  f"val_mse={val_loss:.4f}")

    fname = MODELS_DIR / f"{cell}_junction{junction_id}.pt"
    torch.save({"state_dict": model.state_dict(),
                "scaler_min": scaler.data_min_.tolist(),
                "scaler_max": scaler.data_max_.tolist()}, fname)
    return model, scaler


def forecast_next(model, scaler, recent_values: np.ndarray, device="cpu"):
    """recent_values: last WINDOW raw vehicle_count readings -> returns
    HORIZON future raw predictions."""
    scaled = scaler.transform(recent_values.reshape(-1, 1)).flatten()
    x = torch.tensor(scaled, dtype=torch.float32).view(1, -1, 1).to(device)
    model.eval()
    with torch.no_grad():
        pred_scaled = model(x).cpu().numpy().flatten()
    pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    return pred


if __name__ == "__main__":
    df = load_historical_data()

    print("=== Training regression baseline ===")
    reg_model, metrics = train_regression_model(df)
    print("Regression metrics:", metrics)

    print("\n=== Training LSTM (junction 1) ===")
    lstm_model, lstm_scaler = train_sequence_model(df, junction_id=1, cell="lstm", epochs=15)

    print("\n=== Training GRU (junction 1) ===")
    gru_model, gru_scaler = train_sequence_model(df, junction_id=1, cell="gru", epochs=15)

    # quick sanity forecast
    recent = df[df.junction_id == 1].sort_values("datetime")["vehicle_count"].values[-WINDOW:]
    print("\nNext", HORIZON, "hours forecast (LSTM):", forecast_next(lstm_model, lstm_scaler, recent).round(1))
    print("Next", HORIZON, "hours forecast (GRU): ", forecast_next(gru_model, gru_scaler, recent).round(1))
