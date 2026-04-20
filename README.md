# 📊 Customer Purchase Behavior Analytics — E-Commerce

> Industry-level analytics system with EDA, Machine Learning, interactive dashboard,
> real-time simulation, and automated report generation.

---

## 🗂️ Project Structure

```
ecommerce_analytics/
├── app.py                      # Main Streamlit Dashboard
├── requirements.txt            # Python dependencies
├── data/
│   └── generate_dataset.py     # Synthetic dataset generator
├── models/
│   └── ml_model.py             # Linear Regression profit predictor
├── utils/
│   ├── preprocessing.py        # Data loading, cleaning, feature engineering
│   └── insights.py             # Insight computation + HTML report export
└── exports/                    # Auto-generated reports saved here
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)

### Step 1 — Create Virtual Environment (Recommended)
```bash
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on macOS / Linux:
source venv/bin/activate
```

### Step 2 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run the Dashboard
```bash
streamlit run app.py
```

The app will open automatically at: **http://localhost:8501**

---

## 🚀 Usage Guide

### Loading Data
1. Open the sidebar (left panel)
2. Select **"Use Sample Dataset"** → click **"Load Sample Data"**
   - OR select **"Upload CSV"** and upload your own e-commerce CSV file

### CSV Format (for custom upload)
Your CSV must contain these columns:
```
Order Date, Sales, Profit, Discount, Quantity, Category, Sub-Category, Segment
```
Optional but supported: `Region`, `Ship Mode`, `Order ID`, `Customer ID`

### Training the ML Model
1. Load data first
2. Click **"🚀 Train Model"** in the sidebar
3. Navigate to the **ML Prediction** tab to see results

### Predicting Profit
- Go to **ML Prediction** tab
- Enter Sales amount, Discount %, and Quantity
- Click **"🚀 Predict Profit"**

### Exporting Reports
- Click **"📄 Export HTML Report"** in sidebar
- Download the generated HTML report

---

## 📊 Dashboard Tabs

| Tab | Contents |
|-----|----------|
| 📈 Overview | KPIs, Monthly Trends, Category/Sub-category charts |
| 🔬 Deep Analysis | Segment analysis, Discount impact, Heatmap, Scatter |
| 🤖 ML Prediction | Model metrics, Predicted vs Actual, Profit predictor |
| 💡 Insights | Business intelligence, Recommendations, Loss detection |
| 🔄 Live Simulation | Real-time order simulation with live charts |

---

## 🧠 Machine Learning Details

- **Algorithm**: Linear Regression (sklearn)
- **Features**: Sales, Discount, Quantity
- **Target**: Profit
- **Split**: 80% Train / 20% Test
- **Evaluation**: R² Score, MAE, RMSE
- **Feature Scaling**: StandardScaler

---

## 🔧 Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Port already in use | Run `streamlit run app.py --server.port 8502` |
| Blank dashboard | Click "Load Sample Data" in sidebar first |
| Model not trained error | Click "Train Model" button in sidebar |

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | ≥1.32 | Dashboard UI |
| pandas | ≥2.0 | Data processing |
| numpy | ≥1.24 | Numerical ops |
| plotly | ≥5.18 | Interactive charts |
| scikit-learn | ≥1.3 | ML model |
| openpyxl | ≥3.1 | Excel support |

---

*Built for industry-level analytics. Production-ready code.*
