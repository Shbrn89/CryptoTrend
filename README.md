# CryptoTrend

A Streamlit dashboard that classifies the next-day price direction of Bitcoin (Bullish or Bearish) from historical OHLCV data and technical indicators, and compares three machine learning models.

## Features

- Upload a Bitcoin daily price CSV, or place `Bitcoin_history_data.csv` in the project folder.
- Automatic data validation and cleaning (missing columns, currency symbols and thousands separators, empty rows).
- Technical indicator charts built with Plotly.
- Model comparison on accuracy, precision, recall, and F1-score.
- Live prediction: enter a new day of OHLCV values and get a Bullish or Bearish prediction from the final model.

Dashboard tabs: Dashboard, Prediction, Dataset, Technical Indicators, Model Evaluation, and Feedback (a short user-testing form).

## How it works

**Target.** For each day, the label is 1 (Bullish) if the next day's close is higher than today's close, otherwise 0 (Bearish). The last row has no next day and is dropped.

**Features.** Open, High, Low, Close, Volume, Market Cap, plus engineered indicators:

- Moving averages: MA5, MA10, MA20
- RSI (14-day)
- MACD (12/26 EMA), signal line (9), and histogram
- Daily return, price range, open-close difference
- Rolling volatility (5 and 10 days)

**Models.**

| Model | Setup |
|---|---|
| Logistic Regression | Standardized features, `max_iter=1000` |
| SVM | RBF kernel, standardized features |
| Random Forest | 300 trees, `class_weight="balanced"` (final model used for prediction) |

**Validation.** The data is split chronologically (first 80% for training, last 20% for testing) with no shuffling, so the model is never trained on data from after the test period. Metrics are computed on the test portion and shown in the Model Evaluation tab. The final prediction always uses Random Forest, as defined in the project design, even if another model scores higher in the evaluation table (the app shows both).

## Dataset

The dataset is not included. Use any Bitcoin daily history CSV with these columns: `Date`, `Open`, `High`, `Low`, `Close`, `Volume`. `Market Cap` is optional; if missing, it is approximated as Close × Volume.

## Run locally

```bash
git clone https://github.com/Shbrn89/CryptoTrend
cd CryptoTrend
pip install -r requirements.txt
streamlit run app.py
```

Then upload your CSV from the sidebar.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface and tabs |
| `dataset_handler.py` | Dataset validation and cleaning |
| `feature_engineering.py` | Technical indicators and feature list |
| `ml_model.py` | Target creation, chronological split, model training and evaluation |
| `visualization.py` | Plotly charts |
| `style.css` | Dashboard styling |

## Limitations

- Next-day crypto price direction is very noisy; results on a single chronological split can vary with the period tested.
- Only one train/test split is used, with no walk-forward validation or hyperparameter tuning.
- Predictions use daily price data only (no news, sentiment, or on-chain data).
- This is a learning project, not financial advice or a trading system.

## Tech stack

Python, Streamlit, Pandas, NumPy, scikit-learn, Plotly
