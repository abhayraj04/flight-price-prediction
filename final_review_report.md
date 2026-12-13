# Final Review & Audit Report — PRCP-1025-FlightPricePrediction

**Project ID:** `PRCP-1025-FlightPricePrediction`  
**Audit Date:** 2026-12-13  

---

## Milestone Status Summary

| Milestone | Status | Summary |
|---|---|---|
| **Notebook completed** | **PASS** | Executed all 56 cells (28 code cells) from a fresh `python3` kernel (`606.48s`), zero errors, zero warnings, zero personal absolute paths. |
| **Streamlit application built** | **PASS** | Built `app.py` (`Flight Price Predictor`) with exact 15-feature pipeline parity, schema validation, sample loaders, Reset button, Model Performance tab, About tab, and historical disclaimer. |
| **Local application tested** | **PASS** | Verified missing-artifact handling, 6 real dataset samples, invalid input rejections, unseen category warnings, live `streamlit run app.py` HTTP `200` / `/_stcore/health` `ok`, and interactive browser rendering (`http://localhost:8504`). |
| **Cloud deployment completed** | **PASS** | Deployed on Streamlit Community Cloud at https://flight-price-prediction-dtgfnuzdrusykvnzd9ak2t.streamlit.app/ (from GitHub `abhayraj04/flight-price-prediction`, branch `main`, entry `app.py`); verified HTTP `200`, UI rendering, and default fare prediction (`₹6,218`) in live browser testing. |

---

## Detailed 12-Section Audit

### 1. DataMites Assignment Compliance — **PASS**
- **Evidence:** All 5 assignment requirements and all 23 structured sections are consolidated into the single submission notebook [PRCP-1025-FlightPricePrediction.ipynb](PRCP-1025-FlightPricePrediction.ipynb), including a complete business conclusion under Section 23 using exact executed metrics.
- **Note:** Official DataMites project requirements (`PRCP-1025-FlightPricePrediction`) and dataset specifications were verified against `README.md`.

### 2. Data Quality and EDA — **PASS**
- **Evidence:** Audited all `10,683` raw rows × `11` columns in [data/Flight_Fare.xlsx](data/Flight_Fare.xlsx):
  - Removed `1` row (`index 9039`) missing `Route` and `Total_Stops`, and `220` exact duplicates → `10,462` clean unique rows (`8,972` schedule groups).
  - Normalized `'No Info'` → `'No info'` (`3` rows); discarded `141` corrupted `Arrival_Time` date suffixes (`-5` to `+4` day offsets); converted multi-stop `< 30m` duration (`index 6474`, `5m`) to `NaN` for fold-level median imputation; preserved valid high-fare business/March-1 flights (`max = ₹79,512`).
  - Produced 6 non-redundant multi-panel EDA charts with titles, units, and quantitative summaries.

### 3. Leakage Prevention — **PASS**
- **Evidence:**
  - Exact duplicates (`220`) were removed prior to splitting.
  - Primary split (`80%` train `8,381` / `20%` untouched test `2,081`) used `GroupShuffleSplit` on `schedule_group_id` with `assert len(overlap) == 0` verified at runtime.
  - All stateful preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`, `CountVectorizer(min_df=15)`, and `TransformedTargetRegressor`) ran inside `sklearn` `Pipeline` / `ColumnTransformer` per 5-fold `GroupKFold` fold.
  - Permutation importance and `TreeExplainer` SHAP were computed strictly on CV validation Fold 0 (`X_va_fold`), never on `X_test`.

### 4. Model Comparison and Tuning — **PASS**
- **Evidence:** Benchmarked 13 pipelines (`DummyRegressor`, `LinearRegression`, `Ridge`, `Lasso`, `DecisionTreeRegressor`, `RandomForestRegressor`, `ExtraTreesRegressor`, `GradientBoostingRegressor`, `HistGradientBoostingRegressor`, `XGBRegressor`, `CatBoostRegressor`, plus `log1p` target variants) on 5-fold `GroupKFold` CV (`0` failed fits).
- Tuned 4 top candidate families via `RandomizedSearchCV` (`refit="rmse"`) strictly on `X_train`:
  - `ExtraTreesRegressor_Tuned`: **MAE `₹574.28 ± ₹8.69`**, **RMSE `₹1,360.11 ± ₹194.83`**, **$R^2$ `0.9113 ± 0.0210`**
  - `XGBRegressor_Tuned`: MAE `₹687.09 ± ₹11.08`, RMSE `₹1,450.86 ± ₹215.53`, $R^2$ `0.90 ± 0.02`
  - `CatBoostRegressor_Tuned`: MAE `₹711.67 ± ₹21.30`, RMSE `₹1,473.76 ± ₹194.14`, $R^2$ `0.90 ± 0.02`
  - `XGBRegressor_Log_Tuned`: MAE `₹650.11 ± ₹12.82`, RMSE `₹1,477.66 ± ₹246.20`, $R^2$ `0.90 ± 0.03`

### 5. Untouched Test Evaluation — **PASS**
- **Evidence:** Evaluated `ExtraTreesRegressor_Tuned` once on `X_test` (`n = 2,081`):
  - **MAE:** `₹521.12` (vs Dummy Median `₹3,705.05`)
  - **RMSE:** `₹1,113.35` (vs Dummy Median `₹4,884.58`)
  - **$R^2$:** `0.9455` (vs Dummy Median `-0.0485`)
  - **Tolerance & Bias:** `86.0%` within `±₹1,000`, `94.6%` within `±₹2,000`, mean bias `-₹35.28`.

### 6. Chronological Evaluation Limitations — **PASS**
- **Evidence:** Sections 12, 17, 22, and 23 explicitly identify the `>= 2019-06-09` check (`n = 2,165`; MAE `₹702.58`, RMSE `₹1,072.01`, $R^2$ `0.9178`) as an **exploratory chronological stress test**, reported in a separate table (`chrono_eval_df`) and never merged with untouched test results, noting that hyperparameter tuning used the full March–June `X_train` split.

### 7. Notebook Reproducibility — **PASS**
- **Evidence:** Executed top-to-bottom from a fresh `python3` kernel via `nbclient` (`606.48s`): `0` errors, `0` stderr warnings, `0` unexecuted code cells, `0` personal absolute paths in either source cells or saved outputs (`Source personal path hits: []`, `Output personal path hits: []`). Relative paths (`data/Flight_Fare.xlsx`, `artifacts/flight_price_pipeline.joblib`) and official URL download fallback verified.

### 8. Artifact Loading and Parity — **PASS**
- **Evidence:** Serialized `artifacts/flight_price_pipeline.joblib` with lossless `compress=3` (`37.65 MB`). Verified `max_abs_diff = 0.000000000000` (`0.00e+00`) across 25 test rows inside the notebook and verified standalone `joblib.load()` + `.predict()` in an isolated Python process.

### 9. Streamlit Application Implementation — **PASS**
- **Evidence:** Implemented `app.py` (`Flight Price Predictor`) with `@st.cache_resource` artifact loading (zero retraining), exact 15-column `build_feature_dataframe()` and `extract_intermediate_layovers()` parity, full categorical/date/time/duration/stops/layover inputs matching training schema, Reset button, `Model Performance` tab, `About the Project` tab, and visible historical disclaimer.

### 10. Streamlit Functional Testing — **PASS**
- **Evidence:**
  - Executed `test_streamlit_app.py`: verified missing-artifact `FileNotFoundError` handling without personal path exposure, `6` real dataset samples with `assert X_app.equals(X_nb)` and `< 1e-9` prediction parity (`₹6,218`, `₹7,662`, `₹13,882`, `₹79,512`, `₹5,192`, `₹2,650`), `4` invalid-input rejections (`Delhi→New Delhi`, `0m` duration, `<30m` multi-stop, stop/layover count mismatch), and unseen category/corridor warnings (`Trujet`, out-of-corridor `Delhi→Banglore`).
  - Live server HTTP probe (`streamlit run app.py --server.headless true --server.port 8503`): `/_stcore/health` returned `ok` and `/` returned HTTP `200` (`6,467` bytes, zero stderr errors).
  - Live browser verification (`http://localhost:8504`, `final_step_14.png` copied to `screenshots/streamlit_app_preview.png`): verified hero header, default prediction card (`₹6,218`), `Model Performance` metrics, `About the Project` tab, and adjusted Reset button column ratio `[3.2, 1.3]` followed by re-verification.

### 11. Deployment Readiness — **PASS**
- **Evidence:**
  - Minimal runtime `requirements.txt` (`streamlit>=1.40.0`, `pandas>=2.2.0`, `numpy>=2.0.0`, `scikit-learn==1.9.1`, `joblib>=1.4.0`), `.gitignore`, `README.md`, `app.py`, and compressed `artifacts/flight_price_pipeline.joblib` (`37.65 MB`, below GitHub's 100 MB file limit).
  - Pushed to GitHub (`https://github.com/abhayraj04/flight-price-prediction`, `main` branch) and deployed live on Streamlit Community Cloud at https://flight-price-prediction-dtgfnuzdrusykvnzd9ak2t.streamlit.app/.
  - Verified the live cloud URL in a browser (`HTTP 200`, `Flight Price Predictor` UI loaded with zero tracebacks, and clicking **Predict Flight Price** returned `₹6,218` for the default `IndiGo` `CCU → NAG → BLR` itinerary).

### 12. Remaining Limitations — **PASS (Documented)**
- **Evidence:** Documented in Notebook Section 22, Section 23, `README.md`, and `app.py`: historical Mar–Jun 2019 window only, unobserved `days_to_departure` and fare-bucket inventory (191 multi-price schedule groups), `Jet Airways` historical share, and exploratory (non-independent) chronological stress test scope.
