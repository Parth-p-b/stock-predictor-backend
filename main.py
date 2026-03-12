from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings("ignore")

app = FastAPI(title="Stock LSTM Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    symbol: str
    forecast_days: int = 14
    lookback: int = 60

class PredictResponse(BaseModel):
    symbol: str
    historical: list
    predictions: list
    metrics: dict
    model_summary: dict

def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='huber', metrics=['mae'])
    return model

def create_sequences(data, lookback):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

@app.get("/")
def root():
    return {"status": "online", "model": "LSTM Stock Predictor v1.0"}

@app.get("/stocks")
def get_stocks():
    return {
        "stocks": [
            {"symbol": "AAPL", "name": "Apple Inc."},
            {"symbol": "GOOGL", "name": "Alphabet Inc."},
            {"symbol": "TSLA", "name": "Tesla Inc."},
            {"symbol": "MSFT", "name": "Microsoft"},
            {"symbol": "AMZN", "name": "Amazon"},
            {"symbol": "NVDA", "name": "NVIDIA"},
            {"symbol": "META", "name": "Meta Platforms"},
        ]
    }

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    symbol = req.symbol.upper()
    forecast_days = max(1, min(req.forecast_days, 30))
    lookback = req.lookback

    # --- Fetch real data from Yahoo Finance ---
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="2y")
        if df.empty:
            raise HTTPException(status_code=404, detail=f"No data found for symbol '{symbol}'")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    closes = df["Close"].values.reshape(-1, 1)
    dates = df.index.strftime("%Y-%m-%d").tolist()

    # --- Scale data ---
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(closes)

    # --- Create sequences ---
    X, y = create_sequences(scaled, lookback)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    split = int(len(X) * 0.85)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # --- Build & Train LSTM ---
    model = build_lstm_model((lookback, 1))
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=30,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[early_stop],
        verbose=0
    )

    # --- Evaluate ---
    y_pred_test = model.predict(X_test, verbose=0)
    y_pred_inv = scaler.inverse_transform(y_pred_test)
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))

    rmse = float(np.sqrt(np.mean((y_pred_inv - y_test_inv) ** 2)))
    mae = float(np.mean(np.abs(y_pred_inv - y_test_inv)))
    mape = float(np.mean(np.abs((y_test_inv - y_pred_inv) / y_test_inv)) * 100)

    # --- Forecast future prices ---
    last_sequence = scaled[-lookback:].reshape(1, lookback, 1)
    future_prices = []

    for _ in range(forecast_days):
        pred = model.predict(last_sequence, verbose=0)[0, 0]
        future_prices.append(pred)
        last_sequence = np.append(last_sequence[:, 1:, :], [[[pred]]], axis=1)

    future_prices_inv = scaler.inverse_transform(
        np.array(future_prices).reshape(-1, 1)
    ).flatten().tolist()

    # --- Build future dates ---
    last_date = df.index[-1]
    import pandas as pd
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days)
    future_dates_str = [d.strftime("%Y-%m-%d") for d in future_dates]

    # --- Historical data (last 90 days) ---
    historical = [
        {"date": dates[i], "price": round(float(closes[i][0]), 2)}
        for i in range(max(0, len(dates) - 90), len(dates))
    ]

    predictions = [
        {"date": future_dates_str[i], "predicted": round(future_prices_inv[i], 2)}
        for i in range(forecast_days)
    ]

    epochs_ran = len(history.history['loss'])
    final_loss = round(history.history['loss'][-1], 6)
    final_val_loss = round(history.history['val_loss'][-1], 6)

    return PredictResponse(
        symbol=symbol,
        historical=historical,
        predictions=predictions,
        metrics={
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape": round(mape, 2),
            "epochs_trained": epochs_ran,
            "final_loss": final_loss,
            "final_val_loss": final_val_loss,
        },
        model_summary={
            "architecture": "LSTM",
            "layers": "128 → 64 → 32 → Dense(16) → Dense(1)",
            "dropout": 0.2,
            "optimizer": "Adam",
            "loss_fn": "Huber",
            "lookback_days": lookback,
            "training_samples": int(split),
        }
    )
