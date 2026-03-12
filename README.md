# LSTM Stock Price Predictor — Full Stack

Real LSTM neural network (TensorFlow) + FastAPI backend + React frontend.
Fetches live stock data from Yahoo Finance.

---

## Project Structure

```
stock-predictor/
├── backend/
│   ├── main.py           ← FastAPI + LSTM model
│   └── requirements.txt
└── frontend/
    └── src/
        └── App.jsx       ← React frontend
```

---

## ⚙️ Backend Setup (Python + FastAPI)

### 1. Create a virtual environment
```bash
cd backend
python -m venv venv

# Activate it:
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
> ⚠️ TensorFlow install may take a few minutes.

### 3. Run the FastAPI server
```bash
uvicorn main:app --reload --port 8000
```

Backend will be live at: http://localhost:8000
API docs at: http://localhost:8000/docs

---

## 🖥️ Frontend Setup (React + Vite)

### 1. Create Vite project
```bash
cd frontend
npm create vite@latest . -- --template react
npm install
npm install recharts
```

### 2. Replace App.jsx
Copy the `App.jsx` file into `frontend/src/App.jsx`

### 3. Run the frontend
```bash
npm run dev
```

Frontend will be live at: http://localhost:5173

---

## 🚀 How It Works

1. User selects a stock (AAPL, TSLA, etc.) and forecast horizon
2. Frontend calls `POST /predict` on FastAPI backend
3. Backend fetches 2 years of real data from Yahoo Finance via `yfinance`
4. Data is normalized with MinMaxScaler
5. LSTM model (3 layers: 128→64→32 units) is trained from scratch
6. Model forecasts N future days
7. Results (historical + predictions + metrics) sent back to frontend
8. Frontend renders interactive chart + forecast table

---

## 📊 Model Architecture

```
Input (60-day sequence)
    ↓
LSTM(128) + Dropout(0.2)
    ↓
LSTM(64)  + Dropout(0.2)
    ↓
LSTM(32)  + Dropout(0.2)
    ↓
Dense(16, relu)
    ↓
Dense(1) → Predicted Price
```

- **Loss Function**: Huber (robust to outliers)
- **Optimizer**: Adam
- **Early Stopping**: patience=5
- **Train/Test Split**: 85% / 15%

---

## 📦 Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Model | TensorFlow / Keras LSTM |
| Data | yfinance (Yahoo Finance) |
| Preprocessing | scikit-learn MinMaxScaler |
| Backend | FastAPI + Uvicorn |
| Frontend | React 18 + Vite |
| Charts | Recharts |

---

> ⚠️ For educational purposes only. Not financial advice.
