# NNCryptoUp 🧠

**AI-powered cryptocurrency trading assistant for short-term signal prediction.**

NNCryptoUp is a machine learning system that predicts the direction of cryptocurrency price movements (UP / FLAT / DOWN) over the next 4 candles using an ensemble of three models: LightGBM, LSTM, and TCN.

---

## What It Does

- Fetches live OHLCV data from Binance via ccxt
- Engineers 40+ technical features (RSI, MACD, ADX, Bollinger Bands, ATR, volume profile, time encoding)
- Runs three independent models and averages their probability outputs
- Displays a confidence-weighted signal with a tradeable/skip recommendation
- Visualizes candlestick charts with EMA 20, EMA 50, and Bollinger Bands overlays
- Shows the latest candle data table in Moscow Time (MSK)

---

## Models

| Model | Architecture | Lookback |
|---|---|---|
| LightGBM | Gradient boosting on tabular features | 1 candle (snapshot) |
| LSTM | Bidirectional LSTM + Attention (PyTorch) | 120 candles |
| TCN | Temporal Convolutional Network with dilated residual blocks (PyTorch) | 30 candles |

All three models vote on each prediction. The final signal is the average of their softmax probability outputs.

---

## Supported Assets

| Symbol | Timeframes |
|---|---|
| BTC/USDT | 4h, 1d |
| ETH/USDT | 4h, 1d |
| SOL/USDT | 4h, 1d |
| ADA/USDT | 4h, 1d |
| XRP/USDT | 4h, 1d |

---

## Performance

Evaluated using walk-forward cross-validation (5 splits, no data leakage):

| Model | Avg F1 | Avg Accuracy |
|---|---|---|
| LightGBM | 0.523 | 0.539 |
| LSTM | 0.523 | 0.539 |
| TCN | **0.552** | **0.508** |
| Ensemble | ~0.55–0.58 | — |

> Baseline (random): F1 = 0.500. All models outperform random guessing.
> Tested on unseen data only. Models were trained on 2021–2024 data.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data | ccxt, pandas, numpy |
| Features | pandas-ta |
| Models | PyTorch (LSTM, TCN), LightGBM, scikit-learn |
| Dashboard | Streamlit, Plotly |
| Serialization | joblib, torch.save |

---

## Project Structure
```
NNCryptoUp/
├── dashboard.py             # Streamlit UI
├── pipeline.py              # Prediction pipeline
├── features_engineering.py  # Feature computation
├── Models/
│   ├── model_lgbm.py        # LightGBM predictor
│   ├── model_lstm.py        # LSTM predictor
│   └── model_tcn.py         # TCN predictor
├── Utilities/
│   └── data.py              # ccxt data fetcher
├── SavedModels/             # Trained model weights
└── logo.png
```

---

## Signal Logic
```
Confidence >= 60% and Signal != FLAT  →  ✅ TRADE
Confidence <  60% or Signal == FLAT   →  ⏸  SKIP
```

Each signal comes with individual model breakdowns (DOWN / FLAT / UP probabilities) so you can see how much each model agrees.

---

## Disclaimer

This project is for educational and research purposes only.
Cryptocurrency trading involves substantial risk of loss.
Past model performance does not guarantee future results.
Always paper-trade before deploying real capital.
