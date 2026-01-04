# S&P 500 Time Series Forecasting with LSTM & GRU

This project implements a **deep learning–based time series forecasting pipeline** to predict the **closing price of the S&P 500 index** using **recurrent neural networks (LSTM and GRU)** built with **PyTorch**.

The objective is to model the temporal dependencies of financial data and evaluate the ability of recurrent architectures to capture market dynamics.

---

## 📌 Project Overview

- **Task**: Financial time series forecasting
- **Target**: S&P 500 closing price
- **Models**: LSTM & GRU
- **Framework**: PyTorch
- **Data Source**: Yahoo Finance
- **Evaluation Metric**: Mean Squared Error (MSE)
- **Approach**: Sliding window sequence prediction

---

## 📂 Dataset

Historical data for the S&P 500 index (`^GSPC`) is downloaded using **Yahoo Finance**.

- **Period**: January 1999 → January 2024
- **Features**:
  - Open
  - High
  - Low
  - Close
  - Adj Close
  - Volume

The **Close price** is used as the prediction target.

---

## 🔍 Exploratory Data Analysis (EDA)

The project includes:
- Correlation analysis (heatmaps)
- Pairwise feature visualization
- Moving averages (SMA 10, 20, 50 days)
- Visualization of price evolution

This helps understand trends, volatility, and feature relationships.

---

## ⚙️ Data Preprocessing

1. **Chronological split** (no shuffling):
   - 80% Train
   - 10% Validation
   - 10% Test

2. **Normalization**:
   - Min-Max Scaling in range `[0, 1]`

3. **Sequence creation**:
   - Sliding window of **20 time steps**
   - Each input sequence predicts the next closing price

---

## 🧠 Model Architectures

### LSTM Model
- Hidden size: 200
- Layers: 1
- Dropout: 0.2
- Fully connected output layer

### GRU Model
- Hidden size: 100
- Layers: 1
- Dropout: 0.5
- Fully connected output layer

Both models predict **one-step-ahead closing prices**.

---

## 🚀 Training Setup

- **Optimizer**: Adam
- **Loss Function**: Mean Squared Error (MSE)
- **Batch size**: 128
- **Epochs**:
  - LSTM: 150
  - GRU: 100
- **Device**: GPU (CUDA) if available, otherwise CPU

---

## 📈 Evaluation

Evaluation is performed on the **test set** using:

- **Mean Squared Error (MSE)**
- Visual comparison between:
  - True closing prices
  - Predicted values

This allows both **quantitative** and **qualitative** assessment of model performance.

---

## 📊 Results Visualization

- Line plots comparing **true vs predicted prices**
- Training vs validation loss tracking
- Moving average overlays for trend comparison

---

## 🔬 Model Comparison

The project enables comparison between:
- LSTM vs GRU
- Training stability
- Generalization on unseen data

This highlights architectural trade-offs in financial time series modeling.

---

## 📦 Dependencies

```bash
pip install torch torchvision
pip install numpy pandas matplotlib seaborn
pip install scikit-learn yfinance torchmetrics
````

---

## 🔮 Possible Improvements

* Multi-feature input (OHLCV)
* Multi-step forecasting
* Log-returns instead of raw prices
* Attention-based models
* Transformer architectures
* Walk-forward validation
* Risk-adjusted evaluation metrics

---

## 📜 Disclaimer

This project is for **educational and research purposes only** and **does not constitute financial advice**.
