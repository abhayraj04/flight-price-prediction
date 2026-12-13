# Flight Price Prediction — DataMites Capstone & Streamlit App

**Project ID:** `PRCP-1025-FlightPricePrediction`  
**Live Streamlit App:** https://flight-price-prediction-dtgfnuzdrusykvnzd9ak2t.streamlit.app/  
**GitHub Repository:** https://github.com/abhayraj04/flight-price-prediction

A reproducible machine learning capstone project and interactive Streamlit web application for estimating domestic Indian flight fares (`Price` in INR) using a leakage-free `scikit-learn` + `ExtraTreesRegressor` pipeline.

---

## Features
- **Comprehensive Capstone Notebook (`PRCP-1025-FlightPricePrediction.ipynb`):** Covers data quality auditing, deterministic cleaning, EDA, non-redundant feature engineering, leakage-safe schedule-group validation (`GroupShuffleSplit` + 5-fold `GroupKFold`), 13-model benchmarking, hyperparameter tuning, untouched test evaluation, residual/subgroup analysis, validation-fold permutation importance & SHAP, and serialized artifact parity verification.
- **Interactive Streamlit Web App (`app.py`):**
  - **Flight Price Predictor** interface with clean, responsive layout, real dataset sample loaders, strict schema validation, and instant fare estimates formatted in INR (`₹`).
  - Uses the exact serialized training pipeline (`artifacts/flight_price_pipeline.joblib`) via `@st.cache_resource`—never retrains inside the UI.
  - Dedicated **Model Performance** and **About the Project** tabs displaying verified CV vs untouched test metrics and prediction tolerance results.

---

## Technology Stack
- **Application & Inference Runtime:** Python 3.14, Streamlit, scikit-learn `1.9.1`, pandas, NumPy, joblib
- **Notebook Research & Modeling:** Jupyter, nbclient, matplotlib, seaborn, openpyxl, xgboost, catboost, shap

---

## Project Structure

```text
Flight_Price_Prediction/
│
├── PRCP-1025-FlightPricePrediction.ipynb
├── final_review_report.md
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── artifacts/
│   └── flight_price_pipeline.joblib
│
├── data/
│   └── Flight_Fare.xlsx
│
└── screenshots/
    ├── streamlit_app_preview.png
    └── streamlit_prediction_result.png
```

---

## Dataset Information & Source
- **Official Source:** `https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/flight-fare.zip` (`Flight_Fare.xlsx`, `Sheet1`)
- **Size:** `10,683` raw records × `11` columns (`10,462` clean unique records after removing `1` incomplete row and `220` exact duplicates)
- **Coverage:** 40 sampled departure dates from **March 1, 2019 to June 27, 2019** across 5 origin cities, 6 destination labels, and 12 airlines.

---

## Model Information (`ExtraTreesRegressor_Tuned`)
- **Pipeline Architecture:** `ColumnTransformer` (median `SimpleImputer` + `StandardScaler` on 10 numeric features; `OneHotEncoder(handle_unknown="ignore")` on `Airline`, `Source`, `Destination`, `Additional_Info`; `CountVectorizer(min_df=15)` on intermediate `layover_airports`) + `ExtraTreesRegressor(n_estimators=250, max_features=0.6, max_depth=None)`.
- **5-Fold `GroupKFold` Cross-Validation (`n = 8,381`):**
  - MAE: **₹574.28 ± ₹8.69**
  - RMSE: **₹1,360.11 ± ₹194.83**
  - $R^2$: **0.9113 ± 0.0210**
- **Untouched Schedule-Grouped Test Set (`n = 2,081`, evaluated once):**
  - MAE: **₹521.12** (vs Dummy Median ₹3,705.05)
  - RMSE: **₹1,113.35** (vs Dummy Median ₹4,884.58)
  - $R^2$: **0.9455**
  - Tolerance: **86.0%** within ±₹1,000, **94.6%** within ±₹2,000, mean prediction bias **-₹35.28**

---

## Installation & Local Execution

1. Navigate into the project directory:
   ```bash
   cd Flight_Price_Prediction
   ```
2. Install runtime dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```
   Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## Streamlit Community Cloud Deployment
- **Live Application URL:** https://flight-price-prediction-dtgfnuzdrusykvnzd9ak2t.streamlit.app/
- **Repository:** https://github.com/abhayraj04/flight-price-prediction (`main` branch, entry point `app.py`)

Deployment configuration:
1. Repository includes `app.py`, `requirements.txt`, `artifacts/flight_price_pipeline.joblib` (~37.7 MB with lossless `compress=3`, within GitHub's 100 MB limit), `README.md`, and `.gitignore`.
2. Deployed on [share.streamlit.io](https://share.streamlit.io) with `scikit-learn==1.9.1` matching the serialized artifact.

---

## Limitations & Prediction Disclaimer
- **Historical Window & Market Changes:** Training records cover March–June 2019 only, lack booking lead time (`days_to_departure`) and seat-inventory buckets, and include carriers (`Jet Airways`) that later ceased operations.
- **Disclaimer:** *Flight fare predictions are estimates based on historical data. Actual fares may vary depending on airline pricing, demand, availability, booking time, and other market conditions.*
