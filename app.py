from __future__ import annotations

from datetime import date, time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------------------
# Page Configuration & Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Flight Price Predictor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f2942 0%, #1b4965 60%, #2a6f97 100%);
        color: #ffffff;
        padding: 1.75rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 20px rgba(15, 41, 66, 0.14);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #d8eaf6;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .result-card {
        background: linear-gradient(135deg, #f4f9fd 0%, #eaf4fb 100%);
        border: 1px solid #b6d8ef;
        border-left: 6px solid #1b4965;
        border-radius: 12px;
        padding: 1.4rem 1.6rem;
        margin: 0.75rem 0 1rem 0;
    }
    .result-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #486581;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .result-fare {
        font-size: 2.4rem;
        font-weight: 800;
        color: #0f2942;
        line-height: 1.15;
        margin: 0;
    }
    .result-meta {
        font-size: 0.92rem;
        color: #334e68;
        margin-top: 0.5rem;
    }
    .disclaimer-box {
        background-color: #f8fafc;
        border: 1px solid #dce3ea;
        border-left: 4px solid #627d98;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        font-size: 0.88rem;
        color: #334e68;
        margin-top: 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# Verified Training Schema & Constants (Matching PRCP-1025-FlightPricePrediction)
# ------------------------------------------------------------------------------
ARTIFACT_PATH = Path("artifacts") / "flight_price_pipeline.joblib"

EXPECTED_FEATURE_COLUMNS = [
    "Airline",
    "Source",
    "Destination",
    "Additional_Info",
    "layover_airports",
    "journey_month",
    "journey_day",
    "journey_dayofweek",
    "is_weekend",
    "dep_hour",
    "dep_minute",
    "arr_hour",
    "arr_minute",
    "duration_mins",
    "total_stops",
]

AIRLINE_OPTIONS = [
    "IndiGo",
    "Jet Airways",
    "Air India",
    "Multiple carriers",
    "SpiceJet",
    "Vistara",
    "Air Asia",
    "GoAir",
    "Multiple carriers Premium economy",
    "Jet Airways Business",
    "Vistara Premium economy",
    "Trujet",
]

# Airlines present in the 80% training split OHE categories
TRAINED_AIRLINES = {
    "Air Asia",
    "Air India",
    "GoAir",
    "IndiGo",
    "Jet Airways",
    "Jet Airways Business",
    "Multiple carriers",
    "Multiple carriers Premium economy",
    "SpiceJet",
    "Vistara",
}

SOURCE_OPTIONS = ["Delhi", "Kolkata", "Banglore", "Mumbai", "Chennai"]
DESTINATION_OPTIONS = ["Cochin", "Banglore", "Delhi", "New Delhi", "Hyderabad", "Kolkata"]

CITY_TO_AIRPORT = {
    "Banglore": "BLR",
    "Chennai": "MAA",
    "Cochin": "COK",
    "Delhi": "DEL",
    "Hyderabad": "HYD",
    "Kolkata": "CCU",
    "Mumbai": "BOM",
    "New Delhi": "DEL",
}

OBSERVED_CORRIDORS = {
    ("Banglore", "Delhi"),
    ("Banglore", "New Delhi"),
    ("Chennai", "Kolkata"),
    ("Delhi", "Cochin"),
    ("Kolkata", "Banglore"),
    ("Mumbai", "Hyderabad"),
}

STOP_OPTIONS = ["non-stop", "1 stop", "2 stops", "3 stops", "4 stops"]
STOP_MAP = {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4}

ADDITIONAL_INFO_OPTIONS = [
    "No info",
    "In-flight meal not included",
    "No check-in baggage included",
    "1 Long layover",
    "Change airports",
    "Business class",
    "1 Short layover",
    "2 Long layover",
    "Red-eye flight",
]

TRAINED_ADDITIONAL_INFO = {
    "1 Long layover",
    "1 Short layover",
    "Business class",
    "Change airports",
    "In-flight meal not included",
    "No check-in baggage included",
    "No info",
    "Red-eye flight",
}

# Intermediate layover airport codes learned by CountVectorizer(min_df=15) in training
LAYOVER_AIRPORT_CODES = [
    "BOM", "DEL", "BLR", "HYD", "CCU", "MAA", "AMD", "ATQ", "BBI", "BDQ",
    "BHO", "COK", "GAU", "GOI", "IDR", "IXR", "JAI", "JDH", "LKO", "NAG",
    "PNQ", "RPR", "TRV", "VGA",
]

SAMPLE_FLIGHTS: dict[str, dict[str, Any]] = {
    "Select a real dataset sample...": {},
    "IndiGo | Banglore → New Delhi (Non-stop, Mar 24) — Actual ₹3,897": {
        "airline": "IndiGo",
        "journey_date": date(2019, 3, 24),
        "source": "Banglore",
        "destination": "New Delhi",
        "dep_time": time(22, 20),
        "arr_time": time(1, 10),
        "dur_hours": 2,
        "dur_minutes": 50,
        "stops_label": "non-stop",
        "layover_codes": [],
        "additional_info": "No info",
        "actual_note": "Actual historical fare in dataset: ₹3,897",
    },
    "IndiGo | Kolkata → Banglore (1 Stop via NAG, May 12) — Actual ₹6,218": {
        "airline": "IndiGo",
        "journey_date": date(2019, 5, 12),
        "source": "Kolkata",
        "destination": "Banglore",
        "dep_time": time(18, 5),
        "arr_time": time(23, 30),
        "dur_hours": 5,
        "dur_minutes": 25,
        "stops_label": "1 stop",
        "layover_codes": ["NAG"],
        "additional_info": "No info",
        "actual_note": "Actual historical fare in dataset: ₹6,218",
    },
    "Air India | Kolkata → Banglore (2 Stops via IXR, BBI, May 1) — Actual ₹7,662": {
        "airline": "Air India",
        "journey_date": date(2019, 5, 1),
        "source": "Kolkata",
        "destination": "Banglore",
        "dep_time": time(5, 50),
        "arr_time": time(13, 15),
        "dur_hours": 7,
        "dur_minutes": 25,
        "stops_label": "2 stops",
        "layover_codes": ["IXR", "BBI"],
        "additional_info": "No info",
        "actual_note": "Actual historical fare in dataset: ₹7,662",
    },
    "Jet Airways | Delhi → Cochin (2 Stops via LKO, BOM, Jun 9) — Actual ₹13,882": {
        "airline": "Jet Airways",
        "journey_date": date(2019, 6, 9),
        "source": "Delhi",
        "destination": "Cochin",
        "dep_time": time(9, 25),
        "arr_time": time(4, 25),
        "dur_hours": 19,
        "dur_minutes": 0,
        "stops_label": "2 stops",
        "layover_codes": ["LKO", "BOM"],
        "additional_info": "No info",
        "actual_note": "Actual historical fare in dataset: ₹13,882",
    },
    "SpiceJet | Mumbai → Hyderabad (Non-stop, Mar 27) — Actual ₹1,759": {
        "airline": "SpiceJet",
        "journey_date": date(2019, 3, 27),
        "source": "Mumbai",
        "destination": "Hyderabad",
        "dep_time": time(5, 45),
        "arr_time": time(7, 5),
        "dur_hours": 1,
        "dur_minutes": 20,
        "stops_label": "non-stop",
        "layover_codes": [],
        "additional_info": "No info",
        "actual_note": "Actual historical fare in dataset: ₹1,759",
    },
    "Jet Airways Business | Banglore → New Delhi (1 Stop via BOM, Mar 1) — Actual ₹79,512": {
        "airline": "Jet Airways Business",
        "journey_date": date(2019, 3, 1),
        "source": "Banglore",
        "destination": "New Delhi",
        "dep_time": time(5, 45),
        "arr_time": time(11, 25),
        "dur_hours": 5,
        "dur_minutes": 40,
        "stops_label": "1 stop",
        "layover_codes": ["BOM"],
        "additional_info": "Business class",
        "actual_note": "Actual historical fare in dataset: ₹79,512",
    },
}

HISTORICAL_DISCLAIMER = (
    "Flight fare predictions are estimates based on historical data. Actual fares may vary "
    "depending on airline pricing, demand, availability, booking time, and other market conditions."
)


# ------------------------------------------------------------------------------
# Exact Feature-Engineering & Artifact Loading Parity with Training Notebook
# ------------------------------------------------------------------------------
def extract_intermediate_layovers(route_str: str) -> str:
    """Reproduce notebook logic: return space-separated intermediate codes or 'DIRECT'."""
    parts = [p.strip() for p in str(route_str).split("→") if p.strip()]
    if len(parts) <= 2:
        return "DIRECT"
    return " ".join(parts[1:-1])


def build_route_string(source: str, destination: str, layover_codes: list[str]) -> str:
    """Construct Route string in dataset format: SRC → STOP1 → ... → DST."""
    src_code = CITY_TO_AIRPORT[source]
    dst_code = CITY_TO_AIRPORT[destination]
    segments = [src_code] + [c.strip().upper() for c in layover_codes if c.strip()] + [dst_code]
    return " → ".join(segments)


def build_feature_dataframe(
    airline: str,
    journey_date: date,
    source: str,
    destination: str,
    dep_time: time,
    arr_time: time,
    duration_mins: int,
    stops_label: str,
    layover_codes: list[str],
    additional_info: str,
) -> tuple[pd.DataFrame, str]:
    """Create the exact 15-column input DataFrame expected by flight_price_pipeline.joblib."""
    route_str = build_route_string(source, destination, layover_codes)
    layover_str = extract_intermediate_layovers(route_str)
    total_stops = STOP_MAP[stops_label]
    ts = pd.Timestamp(journey_date)

    features = pd.DataFrame(
        [
            {
                "Airline": str(airline),
                "Source": str(source),
                "Destination": str(destination),
                "Additional_Info": str(additional_info),
                "layover_airports": layover_str,
                "journey_month": int(ts.month),
                "journey_day": int(ts.day),
                "journey_dayofweek": int(ts.dayofweek),
                "is_weekend": int(ts.dayofweek in (5, 6)),
                "dep_hour": int(dep_time.hour),
                "dep_minute": int(dep_time.minute),
                "arr_hour": int(arr_time.hour),
                "arr_minute": int(arr_time.minute),
                "duration_mins": float(duration_mins),
                "total_stops": int(total_stops),
            }
        ],
        columns=EXPECTED_FEATURE_COLUMNS,
    )
    return features, route_str


def validate_flight_inputs(
    airline: str,
    journey_date: date,
    source: str,
    destination: str,
    dep_time: time,
    arr_time: time,
    dur_hours: int,
    dur_minutes: int,
    stops_label: str,
    layover_codes: list[str],
    additional_info: str,
) -> tuple[list[str], list[str]]:
    """Validate user inputs and return (blocking_errors, advisory_warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    if airline not in AIRLINE_OPTIONS:
        errors.append("Selected airline is not in the supported dataset schema.")
    if source not in SOURCE_OPTIONS:
        errors.append("Selected source city is not in the supported dataset schema.")
    if destination not in DESTINATION_OPTIONS:
        errors.append("Selected destination city is not in the supported dataset schema.")
    if additional_info not in ADDITIONAL_INFO_OPTIONS:
        errors.append("Selected additional info option is not in the supported dataset schema.")
    if stops_label not in STOP_MAP:
        errors.append("Selected stops value is invalid.")

    # Prevent identical source & destination (including Delhi vs New Delhi)
    if source == destination or (source == "Delhi" and destination == "New Delhi"):
        errors.append("Source and Destination cannot be the same city. Please choose distinct cities.")

    total_stops = STOP_MAP.get(stops_label, 0)
    total_duration = int(dur_hours) * 60 + int(dur_minutes)

    if total_duration <= 0:
        errors.append("Flight duration must be greater than 0 minutes.")
    elif total_stops > 0 and total_duration < 30:
        errors.append("Multi-stop flights must have a total duration of at least 30 minutes.")

    if len(layover_codes) != total_stops:
        errors.append(
            f"Stop count mismatch: '{stops_label}' requires exactly {total_stops} intermediate layover airport(s), "
            f"but {len(layover_codes)} provided."
        )
    elif total_stops > 0:
        src_code = CITY_TO_AIRPORT.get(source, "")
        dst_code = CITY_TO_AIRPORT.get(destination, "")
        if layover_codes[0] == src_code:
            errors.append(f"First layover airport cannot be the origin airport ({src_code}).")
        if layover_codes[-1] == dst_code:
            errors.append(f"Final layover airport cannot be the destination airport ({dst_code}).")
        if any(layover_codes[i] == layover_codes[i + 1] for i in range(len(layover_codes) - 1)):
            errors.append("Consecutive layover airports cannot be identical.")

    # Advisory warnings (non-blocking)
    if not errors:
        if (source, destination) not in OBSERVED_CORRIDORS:
            warnings.append(
                f"Corridor '{source} → {destination}' did not appear in the 2019 training dataset "
                "(trained corridors: Delhi→Cochin, Kolkata→Banglore, Banglore→Delhi/New Delhi, "
                "Mumbai→Hyderabad, Chennai→Kolkata). Prediction relies on out-of-corridor extrapolation."
            )
        if airline not in TRAINED_AIRLINES:
            warnings.append(
                f"'{airline}' had zero training-fold rows (only test-only rare occurrences in 2019), "
                "so the encoder treats its airline indicator as unseen."
            )
        if additional_info not in TRAINED_ADDITIONAL_INFO:
            warnings.append(
                f"'{additional_info}' was absent from the 80% training split and is treated as unseen by the encoder."
            )
        if journey_date < date(2019, 3, 1) or journey_date > date(2019, 6, 27):
            warnings.append(
                "Training data spans March 1 – June 27, 2019 only; the model uses month/day/weekday "
                "calendar features learned within that historical window."
            )
        dep_total = dep_time.hour * 60 + dep_time.minute
        arr_total = arr_time.hour * 60 + arr_time.minute
        clock_mod = (arr_total - dep_total) % 1440
        dur_mod = total_duration % 1440
        if clock_mod != dur_mod:
            warnings.append(
                f"Entered duration ({dur_hours}h {dur_minutes}m) does not match the clock difference "
                f"between departure ({dep_time.strftime('%H:%M')}) and arrival ({arr_time.strftime('%H:%M')}) modulo 24 hours."
            )

    return errors, warnings


@st.cache_resource(show_spinner="Loading trained ExtraTrees pipeline...")
def load_trained_pipeline(model_path: str):
    """Load the serialized scikit-learn preprocessing + ExtraTreesRegressor pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            "Model artifact 'artifacts/flight_price_pipeline.joblib' was not found. "
            "Run the training notebook or verify deployment files before predicting."
        )
    return joblib.load(path)


def init_default_state() -> None:
    defaults = {
        "sample_choice": "Select a real dataset sample...",
        "airline": "IndiGo",
        "journey_date": date(2019, 5, 12),
        "source": "Kolkata",
        "destination": "Banglore",
        "dep_time": time(18, 5),
        "arr_time": time(23, 30),
        "dur_hours": 5,
        "dur_minutes": 25,
        "stops_label": "1 stop",
        "layover_0": "NAG",
        "layover_1": "BOM",
        "layover_2": "DEL",
        "layover_3": "BLR",
        "additional_info": "No info",
        "last_prediction": None,
        "last_actual_note": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_sample_preset() -> None:
    choice = st.session_state.get("sample_choice", "")
    preset = SAMPLE_FLIGHTS.get(choice, {})
    if not preset:
        return
    st.session_state["airline"] = preset["airline"]
    st.session_state["journey_date"] = preset["journey_date"]
    st.session_state["source"] = preset["source"]
    st.session_state["destination"] = preset["destination"]
    st.session_state["dep_time"] = preset["dep_time"]
    st.session_state["arr_time"] = preset["arr_time"]
    st.session_state["dur_hours"] = preset["dur_hours"]
    st.session_state["dur_minutes"] = preset["dur_minutes"]
    st.session_state["stops_label"] = preset["stops_label"]
    layovers = preset.get("layover_codes", [])
    default_codes = ["BOM", "DEL", "BLR", "HYD"]
    for idx in range(4):
        st.session_state[f"layover_{idx}"] = layovers[idx] if idx < len(layovers) else default_codes[idx]
    st.session_state["additional_info"] = preset["additional_info"]
    st.session_state["last_actual_note"] = preset.get("actual_note", "")
    st.session_state["last_prediction"] = None


def reset_inputs() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_default_state()


# ------------------------------------------------------------------------------
# Main Application UI
# ------------------------------------------------------------------------------
def main() -> None:
    init_default_state()

    st.markdown(
        """
        <div class="hero-card">
            <h1 class="hero-title">✈️ Flight Price Predictor</h1>
            <p class="hero-subtitle">Estimate flight fares using Machine Learning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_perf, tab_about = st.tabs(
        ["🔮 Home / Prediction", "📊 Model Performance", "ℹ️ About the Project"]
    )

    # --------------------------------------------------------------------------
    # TAB 1: Home / Prediction + Flight Details + Prediction Result
    # --------------------------------------------------------------------------
    with tab_predict:
        st.markdown(
            "Enter itinerary details below—or load a verified historical sample—to generate an "
            "estimated domestic Indian flight fare using the trained `ExtraTreesRegressor_Tuned` pipeline."
        )

        # Sample loader & Reset bar
        col_preset, col_reset = st.columns([3.2, 1.3], vertical_alignment="bottom")
        with col_preset:
            st.selectbox(
                "Quick-Load Historical Dataset Example (Optional)",
                options=list(SAMPLE_FLIGHTS.keys()),
                key="sample_choice",
                on_change=apply_sample_preset,
                help="Populates all fields with an actual record from Flight_Fare.xlsx.",
            )
        with col_reset:
            st.button("↺ Reset / Start Again", use_container_width=True, on_click=reset_inputs)

        if st.session_state.get("last_actual_note"):
            st.info(f"Loaded sample record — {st.session_state['last_actual_note']}")

        st.subheader("Flight Details")

        c1, c2, c3 = st.columns(3)
        with c1:
            airline = st.selectbox(
                "Airline",
                options=AIRLINE_OPTIONS,
                key="airline",
                help="Select the operating carrier (and cabin tier where listed).",
            )
            source = st.selectbox(
                "Source City",
                options=SOURCE_OPTIONS,
                key="source",
                help="Origin city from the dataset schema.",
            )
            destination = st.selectbox(
                "Destination City",
                options=DESTINATION_OPTIONS,
                key="destination",
                help="Destination city from the dataset schema.",
            )

        with c2:
            journey_date = st.date_input(
                "Date of Journey",
                key="journey_date",
                min_value=date(2019, 1, 1),
                max_value=date(2030, 12, 31),
                help="Training data covers March 1 – June 27, 2019.",
            )
            dep_time = st.time_input(
                "Departure Time (HH:MM)",
                key="dep_time",
                step=300,
                help="Scheduled departure clock time.",
            )
            arr_time = st.time_input(
                "Arrival Time (HH:MM)",
                key="arr_time",
                step=300,
                help="Scheduled arrival clock time.",
            )

        with c3:
            stops_label = st.selectbox(
                "Number of Stops",
                options=STOP_OPTIONS,
                key="stops_label",
                help="Number of intermediate layovers.",
            )
            dur_c1, dur_c2 = st.columns(2)
            with dur_c1:
                dur_hours = st.number_input(
                    "Duration (Hours)",
                    min_value=0,
                    max_value=60,
                    step=1,
                    key="dur_hours",
                )
            with dur_c2:
                dur_minutes = st.number_input(
                    "Duration (Minutes)",
                    min_value=0,
                    max_value=59,
                    step=5,
                    key="dur_minutes",
                )
            additional_info = st.selectbox(
                "Additional Information",
                options=ADDITIONAL_INFO_OPTIONS,
                key="additional_info",
                help="Service, baggage, meal, or fare notes from the dataset schema.",
            )

        # Intermediate Route / Layover Airports (exact match to CountVectorizer input)
        n_stops = STOP_MAP[stops_label]
        layover_codes: list[str] = []
        if n_stops == 0:
            st.caption(
                f"**Route Summary:** `{CITY_TO_AIRPORT[source]} → {CITY_TO_AIRPORT[destination]}` "
                "(Non-stop; intermediate layover token = `DIRECT`)"
            )
        else:
            st.markdown(f"**Route / Intermediate Layovers ({n_stops} stop{'s' if n_stops > 1 else ''})**")
            lay_cols = st.columns(n_stops)
            for idx in range(n_stops):
                with lay_cols[idx]:
                    code = st.selectbox(
                        f"Stop {idx + 1} Airport",
                        options=LAYOVER_AIRPORT_CODES,
                        key=f"layover_{idx}",
                    )
                    layover_codes.append(code)
            preview_route = build_route_string(source, destination, layover_codes)
            st.caption(f"**Route Summary:** `{preview_route}`")

        st.markdown("")
        predict_clicked = st.button("Predict Flight Price", type="primary", use_container_width=True)

        if predict_clicked:
            errors, warnings = validate_flight_inputs(
                airline=airline,
                journey_date=journey_date,
                source=source,
                destination=destination,
                dep_time=dep_time,
                arr_time=arr_time,
                dur_hours=int(dur_hours),
                dur_minutes=int(dur_minutes),
                stops_label=stops_label,
                layover_codes=layover_codes,
                additional_info=additional_info,
            )

            if errors:
                for err in errors:
                    st.error(err)
                st.session_state["last_prediction"] = None
            else:
                try:
                    pipeline = load_trained_pipeline(str(ARTIFACT_PATH))
                    total_dur_mins = int(dur_hours) * 60 + int(dur_minutes)
                    X_input, route_str = build_feature_dataframe(
                        airline=airline,
                        journey_date=journey_date,
                        source=source,
                        destination=destination,
                        dep_time=dep_time,
                        arr_time=arr_time,
                        duration_mins=total_dur_mins,
                        stops_label=stops_label,
                        layover_codes=layover_codes,
                        additional_info=additional_info,
                    )
                    pred_price = float(pipeline.predict(X_input)[0])
                    st.session_state["last_prediction"] = {
                        "price": pred_price,
                        "route": route_str,
                        "airline": airline,
                        "date": journey_date.strftime("%d %b %Y"),
                        "stops": stops_label,
                        "duration": f"{int(dur_hours)}h {int(dur_minutes)}m",
                        "warnings": warnings,
                        "features": X_input,
                    }
                except FileNotFoundError as exc:
                    st.error(str(exc))
                    st.session_state["last_prediction"] = None
                except Exception:
                    st.error(
                        "Unable to generate prediction due to an unexpected model execution issue. "
                        "Please verify your inputs or check that the saved pipeline artifact is intact."
                    )
                    st.session_state["last_prediction"] = None

        # Prediction Result Card
        result = st.session_state.get("last_prediction")
        if result is not None:
            for warn in result["warnings"]:
                st.warning(warn)

            formatted_fare = f"₹{result['price']:,.0f}"
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Estimated Flight Fare</div>
                    <p class="result-fare">{formatted_fare}</p>
                    <div class="result-meta">
                        <strong>{result['airline']}</strong> &nbsp;|&nbsp;
                        Route: <strong>{result['route']}</strong> &nbsp;|&nbsp;
                        {result['date']} &nbsp;|&nbsp;
                        {result['stops']} &nbsp;|&nbsp;
                        Duration: {result['duration']}
                    </div>
                    <div class="result-meta" style="margin-top:0.65rem; font-size:0.86rem; color:#486581;">
                        This value is a machine learning estimate derived from historical fare patterns,
                        not a live or guaranteed airline ticket fare.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("Inspect Engineered Pipeline Input (15 Training Features)"):
                st.dataframe(result["features"], use_container_width=True, hide_index=True)

        st.markdown(f'<div class="disclaimer-box"><strong>Disclaimer:</strong> {HISTORICAL_DISCLAIMER}</div>', unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # TAB 2: Model Performance
    # --------------------------------------------------------------------------
    with tab_perf:
        st.subheader("Verified Evaluation Metrics (`ExtraTreesRegressor_Tuned`)")
        st.write(
            "All metrics below come directly from the executed DataMites capstone notebook. "
            "Cross-validation metrics measure generalization across 5 schedule-grouped folds on the "
            "training split (`n = 8,381`), whereas untouched test metrics come from a single final "
            "evaluation on the held-out test split (`n = 2,081`)."
        )

        st.markdown("#### 1. Cross-Validation Performance (5-Fold `GroupKFold`, Training Set)")
        cv_c1, cv_c2, cv_c3 = st.columns(3)
        cv_c1.metric("CV MAE", "₹574.28 ± ₹8.69")
        cv_c2.metric("CV RMSE", "₹1,360.11 ± ₹194.83")
        cv_c3.metric("CV R²", "0.9113 ± 0.0210")

        st.markdown("#### 2. Untouched Test Performance (20% Holdout, Evaluated Once)")
        te_c1, te_c2, te_c3 = st.columns(3)
        te_c1.metric("Test MAE", "₹521.12", delta="-₹3,183.93 vs Dummy Median", delta_color="normal")
        te_c2.metric("Test RMSE", "₹1,113.35", delta="-₹3,771.23 vs Dummy Median", delta_color="normal")
        te_c3.metric("Test R²", "0.9455")

        st.markdown("#### 3. Prediction Error Tolerance & Bias (Untouched Test Set)")
        tol_c1, tol_c2, tol_c3 = st.columns(3)
        tol_c1.metric("Within ±₹1,000", "86.0%")
        tol_c2.metric("Within ±₹2,000", "94.6%")
        tol_c3.metric("Mean Prediction Bias", "-₹35.28")

        st.markdown("#### 4. Tuned Candidate Comparison (5-Fold `GroupKFold` CV)")
        tuned_table = pd.DataFrame(
            [
                {"Model": "ExtraTreesRegressor_Tuned", "CV MAE (INR)": "574.28 ± 8.69", "CV RMSE (INR)": "1,360.11 ± 194.83", "CV R²": "0.9113 ± 0.0210"},
                {"Model": "XGBRegressor_Tuned", "CV MAE (INR)": "687.09 ± 11.08", "CV RMSE (INR)": "1,450.86 ± 215.53", "CV R²": "0.90 ± 0.02"},
                {"Model": "CatBoostRegressor_Tuned", "CV MAE (INR)": "711.67 ± 21.30", "CV RMSE (INR)": "1,473.76 ± 194.14", "CV R²": "0.90 ± 0.02"},
                {"Model": "XGBRegressor_Log_Tuned", "CV MAE (INR)": "650.11 ± 12.82", "CV RMSE (INR)": "1,477.66 ± 246.20", "CV R²": "0.90 ± 0.03"},
                {"Model": "DummyRegressor (Median Baseline)", "CV MAE (INR)": "3,591.66 ± 38.32", "CV RMSE (INR)": "4,665.70 ± 167.91", "CV R²": "-0.04 ± 0.01"},
            ]
        )
        st.dataframe(tuned_table, use_container_width=True, hide_index=True)

        st.info(
            "**Important Note on Historical Evaluation:** These cross-validation and untouched test scores "
            "reflect historical March–June 2019 flight listings and do not guarantee current or future prediction accuracy."
        )

    # --------------------------------------------------------------------------
    # TAB 3: About the Project
    # --------------------------------------------------------------------------
    with tab_about:
        st.subheader("About PRCP-1025 — Flight Price Prediction")
        st.markdown(
            """
            - **Project Objective:** Develop an end-to-end, leakage-free machine learning pipeline to estimate domestic Indian flight fares (`Price` in INR) and deliver a reproducible capstone submission plus an interactive deployment interface.
            - **Dataset Overview:** Official DataMites `Flight_Fare.xlsx` dataset (`10,683` raw rows × `11` columns; `10,462` clean unique records across `8,972` schedule groups) spanning 40 sampled departure dates between March 1, 2019 and June 27, 2019.
            - **Machine Learning Approach:**
              - Deterministic cleaning of missing values (`1` row), exact duplicates (`220` rows), case mismatches, and malformed `5m` multi-stop durations.
              - Stateless row-level feature engineering extracting calendar fields (`journey_month`, `journey_day`, `journey_dayofweek`, `is_weekend`), departure/arrival clock hours & minutes, numeric duration, stop counts, and intermediate layover airport codes (`layover_airports`).
              - Leakage-safe `scikit-learn` `ColumnTransformer` + `Pipeline` combining median imputation, standard scaling, `OneHotEncoder(handle_unknown="ignore")`, and `CountVectorizer(min_df=15)` inside 5-fold `GroupKFold` cross-validation.
            - **Selected Model:** `ExtraTreesRegressor_Tuned` (`n_estimators=250`, `max_depth=None`, `max_features=0.6`, `min_samples_split=2`, `min_samples_leaf=1`), loaded directly from `artifacts/flight_price_pipeline.joblib` without retraining.
            - **Technology Stack:** Python 3.14, Streamlit, scikit-learn `1.9.1`, pandas, NumPy, joblib.
            - **Deployment Links:** [Live Streamlit App](https://flight-price-prediction-dtgfnuzdrusykvnzd9ak2t.streamlit.app/) | [GitHub Repository](https://github.com/abhayraj04/flight-price-prediction)
            - **Key Limitations:** Training data is historical (Mar–Jun 2019), omits booking lead time (`days_to_departure`) and fare-inventory buckets, and includes carriers (`Jet Airways`) that later ceased operations.
            """
        )
        st.markdown(f'<div class="disclaimer-box"><strong>Disclaimer:</strong> {HISTORICAL_DISCLAIMER}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
