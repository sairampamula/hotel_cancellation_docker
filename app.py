"""Streamlit serving application for the Hotel Cancellation MLOps Pipeline.

Features:
- Live booking cancellation inference with risk score visualization.
- Production payload and prediction logging for data drift tracking.
- Interactive model lineage, comparison table, and metrics inspector.
- Real-time data drift monitoring dashboard (KS two-sample test).
"""
import datetime as dt
import json
from pathlib import Path

import cloudpickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    generate_sample_inferences,
    load_inference_logs,
    log_inference,
)

# ---------------------------------------------------------------------
# Page configuration & paths
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Hotel Cancellation MLOps Portal",
    page_icon="🏨",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
MODEL_CANDIDATES = [
    MODELS_DIR / "final_model.pkl",
    MODELS_DIR / "best_model.pkl",
]
SCHEMA_PATH = MODELS_DIR / "input_schema.json"
SELECTION_PATH = REPORTS_DIR / "model_selection.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
TRAINING_SUMMARY_PATH = REPORTS_DIR / "training_summary.json"

# Fallback options used only if input_schema.json is unavailable.
DEFAULT_OPTIONS = {
    "hotel": ["Resort Hotel", "City Hotel"],
    "meal": ["BB", "HB", "SC", "Undefined", "FB"],
    "market_segment": [
        "Online TA", "Offline TA/TO", "Groups", "Direct",
        "Corporate", "Complementary", "Aviation", "Undefined",
    ],
    "distribution_channel": ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"],
    "reserved_room_type": list("ABCDEFGHLP"),
    "deposit_type": ["No Deposit", "Non Refund", "Refundable"],
    "customer_type": ["Transient", "Transient-Party", "Contract", "Group"],
    "arrival_date_month": [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ],
}

DEFAULT_COUNTRIES = [
    "PRT", "GBR", "FRA", "ESP", "DEU", "ITA", "IRL", "BEL",
    "BRA", "NLD", "USA", "CHE", "Unknown",
]


# ---------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------
@st.cache_resource
def load_champion_model():
    model_path = next((path for path in MODEL_CANDIDATES if path.exists()), None)
    if model_path is None:
        # Cloud deployment fallback: auto-train champion if data/raw/hotel_bookings.csv exists
        raw_path = BASE_DIR / "data" / "raw" / "hotel_bookings.csv"
        if raw_path.exists():
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import train_test_split
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import FunctionTransformer

            from src.data_preprocessing import build_input_schema
            from src.feature_engineering import add_features, make_preprocessor

            raw_data = pd.read_csv(raw_path)
            drop_cols = [
                "company", "assigned_room_type",
                "reservation_status", "reservation_status_date",
            ]
            cleaned = raw_data.drop(columns=[c for c in drop_cols if c in raw_data.columns])
            cleaned = cleaned.drop_duplicates()
            cleaned = cleaned[(cleaned["adr"] >= 0) & (cleaned["adr"] <= 1000)]

            X = cleaned.drop(columns="is_canceled")
            y = cleaned["is_canceled"]
            X_train, _, y_train, _ = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=42
            )

            fallback_pipeline = Pipeline([
                ("features", FunctionTransformer(add_features, validate=False)),
                ("preprocessor", make_preprocessor(dense=False)),
                ("classifier", RandomForestClassifier(
                    n_estimators=150,
                    max_depth=29,
                    min_samples_split=15,
                    min_samples_leaf=6,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=42,
                )),
            ])
            fallback_pipeline.fit(X_train, y_train)

            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            fallback_path = MODELS_DIR / "final_model.pkl"
            with open(fallback_path, "wb") as file:
                cloudpickle.dump(fallback_pipeline, file)
            if not SCHEMA_PATH.exists():
                with open(SCHEMA_PATH, "w", encoding="utf-8") as file:
                    json.dump(build_input_schema(X), file, indent=2)
            return fallback_pipeline, None
        return None, None

    try:
        with open(model_path, "rb") as file:
            return cloudpickle.load(file), None
    except Exception as exc:
        return None, exc


@st.cache_data
def load_schema() -> dict:
    if SCHEMA_PATH.exists():
        with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


@st.cache_data
def load_reports():
    selection, metrics, comp_df, summary = None, None, None, None
    if SELECTION_PATH.exists():
        with open(SELECTION_PATH, "r", encoding="utf-8") as file:
            selection = json.load(file)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            metrics = json.load(file)
    if COMPARISON_PATH.exists():
        comp_df = pd.read_csv(COMPARISON_PATH)
    if TRAINING_SUMMARY_PATH.exists():
        with open(TRAINING_SUMMARY_PATH, "r", encoding="utf-8") as file:
            summary = json.load(file)
    return selection, metrics, comp_df, summary


model, model_load_error = load_champion_model()
schema = load_schema()
selection, metrics, comp_df, training_summary = load_reports()

categorical_options = schema.get("categorical_options", {})
agent_options = [int(a) for a in schema.get("agent_options", [])]


def choices_for(column: str) -> list[str]:
    values = categorical_options.get(column) or DEFAULT_OPTIONS[column]
    return [str(value) for value in values]


def select_value(column: str, default_index: int = 0) -> str:
    options = choices_for(column)
    if not options:
        options = DEFAULT_OPTIONS[column]
    return st.selectbox(
        column.replace("_", " ").title(),
        options,
        index=min(default_index, len(options) - 1),
    )


# ---------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & Live Monitoring
# ---------------------------------------------------------------------
with st.sidebar:
    st.title("🏨 MLOps Platform")
    st.caption("Automated Champion Model Serving")

    if selection and "champion" in selection:
        champ = selection["champion"]
        crit = champ.get("criteria", {})
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ.get('display_name', champ.get('model_name', 'Unknown'))}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("CV F1", f"{crit.get('cv_f1', 0.0):.3f}")
            st.metric("Test Acc", f"{crit.get('test_accuracy', 0.0):.3f}")
        with col_b:
            st.metric("Test F1", f"{crit.get('test_f1', 0.0):.3f}")
            st.metric("Size", f"{crit.get('model_size_mb', 0.0):.2f} MB")

        with st.expander("Selection Rationale"):
            st.write(champ.get("explanation", "Selected via multi-criteria rules."))
    elif metrics:
        final_name = metrics.get("final_model", "Unknown")
        best_f1_name = metrics.get("best_model_by_test_f1", final_name)
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {final_name.replace('_', ' ')}")

        champ_row = None
        if comp_df is not None and "model" in comp_df.columns:
            matched = comp_df[comp_df["model"] == final_name]
            if not matched.empty:
                champ_row = matched.iloc[0]

        col_a, col_b = st.columns(2)
        with col_a:
            if champ_row is not None and "cv_f1" in champ_row:
                st.metric("CV F1", f"{float(champ_row['cv_f1']):.3f}")
            else:
                st.metric("Test ROC-AUC", f"{metrics.get('final_test_roc_auc', 0.0):.3f}")
            st.metric("Test Acc", f"{metrics.get('final_test_accuracy', 0.0):.3f}")
        with col_b:
            st.metric("Test F1", f"{metrics.get('final_test_f1', 0.0):.3f}")
            if champ_row is not None and "model_size_bytes" in champ_row:
                size_mb = float(champ_row["model_size_bytes"]) / (1024 * 1024)
                st.metric("Size", f"{size_mb:.2f} MB")

        with st.expander("Selection Rationale"):
            st.write(
                f"Serving **{final_name.replace('_', ' ')}** (configured in `params.yaml`). "
                f"Highest test F1 candidate: **{best_f1_name.replace('_', ' ')}**."
            )
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    st.metric("Logged Inferences", len(log_df))

    st.caption("Powered by DVC, MLflow, Optuna & Streamlit")

# ---------------------------------------------------------------------
# Main Application Tabs
# ---------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "🏨 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: LIVE INFERENCE ------------------
with tab_predict:
    st.header("Hotel Booking Cancellation Prediction")
    st.write(
        "Enter the booking details below to estimate whether the reservation "
        "is likely to be cancelled."
    )

    if model is None and model_load_error is None:
        st.error(
            f"Champion model not found at `{MODELS_DIR / 'final_model.pkl'}`. "
            "Please run `dvc repro` to train and select the champion model."
        )
        st.stop()

    if model_load_error is not None:
        st.error(f"Could not load the model: {model_load_error}")
        st.info(
            "Use the same Python environment and compatible package versions "
            "that were used to train and save the model."
        )
        st.stop()

    with st.form("booking_details"):
        st.subheader("1. Hotel and arrival details")
        c1, c2, c3 = st.columns(3)

        with c1:
            hotel = select_value("hotel")
            arrival = st.date_input(
                "Arrival Date",
                value=dt.date.today() + dt.timedelta(days=30),
                min_value=dt.date.today(),
            )

        with c2:
            market_segment = select_value("market_segment")
            distribution_channel = select_value("distribution_channel")

        with c3:
            reserved_room_type = select_value("reserved_room_type")
            meal = select_value("meal")

        MONTHS = DEFAULT_OPTIONS["arrival_date_month"]
        arrival_date_year = arrival.year
        arrival_date_month = MONTHS[arrival.month - 1]
        arrival_date_day_of_month = arrival.day
        arrival_date_week_number = arrival.isocalendar()[1]

        st.divider()
        st.subheader("2. Stay and guest details")
        c1, c2, c3 = st.columns(3)

        with c1:
            adults = st.number_input("Adults", min_value=0, max_value=20, value=2)
            children = st.number_input("Children", min_value=0, max_value=10, value=0)
            babies = st.number_input("Babies", min_value=0, max_value=10, value=0)

        with c2:
            stays_in_weekend_nights = st.number_input(
                "Weekend Nights", min_value=0, max_value=60, value=1
            )
            stays_in_week_nights = st.number_input(
                "Week Nights", min_value=0, max_value=60, value=2
            )
            adr = st.number_input(
                "Average Daily Rate (ADR)", min_value=0.0, max_value=1000.0,
                value=100.0, step=5.0,
            )

        with c3:
            customer_type = select_value("customer_type")
            country_list = [str(c) for c in categorical_options.get("country", [])] or DEFAULT_COUNTRIES
            if "Unknown" not in country_list:
                country_list.append("Unknown")
            country = st.selectbox(
                "Country",
                country_list,
                index=country_list.index("PRT") if "PRT" in country_list else 0,
            )
            if agent_options:
                agent_choice = st.selectbox("Agent ID", ["Unknown"] + agent_options)
            else:
                agent_choice = st.number_input(
                    "Agent ID (0 if unknown)", min_value=0, value=0, step=1
                )

        st.divider()
        st.subheader("3. Booking history and preferences")
        c1, c2, c3 = st.columns(3)

        with c1:
            is_repeated_guest = st.selectbox(
                "Repeated Guest", [0, 1], format_func=lambda x: "Yes" if x else "No"
            )
            previous_cancellations = st.number_input(
                "Previous Cancellations", min_value=0, value=0, step=1
            )
            previous_bookings_not_canceled = st.number_input(
                "Previous Bookings Not Cancelled", min_value=0, value=0, step=1
            )

        with c2:
            booking_changes = st.number_input(
                "Booking Changes", min_value=0, value=0, step=1
            )
            deposit_type = select_value("deposit_type")
            required_car_parking_spaces = st.number_input(
                "Required Car Parking Spaces", min_value=0, max_value=10, value=0
            )

        with c3:
            total_of_special_requests = st.number_input(
                "Total Special Requests", min_value=0, max_value=10, value=0
            )
            lead_time = st.number_input(
                "Lead Time (days)", min_value=0, max_value=1000, value=30
            )
            days_in_waiting_list = st.number_input(
                "Days in Waiting List", min_value=0, max_value=5000, value=0
            )

        submitted = st.form_submit_button(
            "Predict Cancellation", type="primary", width="stretch"
        )

    if submitted:
        if adults + children + babies == 0:
            st.error("Please enter at least one guest.")
            st.stop()

        input_data = {
            "hotel": hotel,
            "lead_time": int(lead_time),
            "days_in_waiting_list": int(days_in_waiting_list),
            "arrival_date_year": int(arrival_date_year),
            "arrival_date_month": arrival_date_month,
            "arrival_date_week_number": int(arrival_date_week_number),
            "arrival_date_day_of_month": int(arrival_date_day_of_month),
            "stays_in_weekend_nights": int(stays_in_weekend_nights),
            "stays_in_week_nights": int(stays_in_week_nights),
            "adults": int(adults),
            "children": int(children),
            "babies": int(babies),
            "meal": meal,
            "country": country,
            "market_segment": market_segment,
            "distribution_channel": distribution_channel,
            "is_repeated_guest": int(is_repeated_guest),
            "previous_cancellations": int(previous_cancellations),
            "previous_bookings_not_canceled": int(previous_bookings_not_canceled),
            "reserved_room_type": reserved_room_type,
            "booking_changes": int(booking_changes),
            "deposit_type": deposit_type,
            "agent": np.nan if agent_choice in ("Unknown", 0) else int(agent_choice),
            "customer_type": customer_type,
            "adr": float(adr),
            "required_car_parking_spaces": int(required_car_parking_spaces),
            "total_of_special_requests": int(total_of_special_requests),
        }

        input_columns = schema.get("input_columns", list(input_data.keys()))
        missing_columns = [column for column in input_columns if column not in input_data]

        if missing_columns:
            st.error(
                "The model schema contains input columns that are not provided "
                f"by this app: {missing_columns}"
            )
            st.stop()

        input_df = pd.DataFrame(
            [[input_data[column] for column in input_columns]],
            columns=input_columns,
        )

        try:
            prediction = int(model.predict(input_df)[0])
            proba_dict = None

            st.divider()
            st.subheader("Prediction result")

            if prediction == 1:
                st.error("⚠️ The model predicts that this booking is likely to be cancelled.")
            else:
                st.success("✅ The model predicts that this booking is likely to be retained.")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                classes = list(model.classes_)
                if 1 in classes:
                    cancellation_probability = float(probabilities[classes.index(1)])
                    retention_probability = 1.0 - cancellation_probability
                    proba_dict = {
                        "Not Canceled": retention_probability,
                        "Canceled": cancellation_probability,
                    }

                    m1, m2 = st.columns(2)
                    m1.metric("Cancellation risk score", f"{cancellation_probability:.1%}")
                    m2.metric("Retention score", f"{retention_probability:.1%}")

                    st.progress(
                        max(0.0, min(1.0, cancellation_probability)),
                        text="Estimated cancellation risk",
                    )

                    st.write("##### Prediction Probabilities")
                    chart_df = pd.DataFrame(
                        list(proba_dict.items()),
                        columns=["Outcome", "Probability"],
                    ).set_index("Outcome")
                    st.bar_chart(chart_df)
            else:
                st.info(
                    "This saved model does not provide calibrated probabilities; "
                    "the predicted class is shown above."
                )

            # Log inference to monitoring CSV
            log_inference(input_df, prediction, proba_dict)

            with st.expander("View submitted booking details"):
                st.dataframe(input_df, width="stretch")

            st.caption(
                "This prediction is an estimate from the trained machine-learning "
                "model, not a guarantee of the booking outcome. The risk score is "
                "not a calibrated probability."
            )

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info(
                "Check that this model file was created from the same training "
                "pipeline and that its required dependencies are installed."
            )

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Criteria Benchmark")

    if comp_df is not None and not comp_df.empty:
        n_models = len(comp_df)
        sort_col = "multi_criteria_score" if "multi_criteria_score" in comp_df.columns else "cv_f1"
        st.write(
            f"All {n_models} candidate classification models were evaluated with 3-fold Stratified CV, "
            "evaluated on the held-out test set, and ranked by benchmark table performance "
            "(Test F1, CV F1, ROC-AUC, and Accuracy):"
        )

        ranked = comp_df.sort_values(sort_col, ascending=False).reset_index(drop=True)
        ranked["Rank"] = np.arange(1, len(ranked) + 1)

        standing_labels = {1: "🏆 Champion", 2: "🥈 Runner-Up", 3: "🥉 3rd Place"}
        ranked["Standing"] = ranked["Rank"].map(lambda r: standing_labels.get(r, f"#{r}"))
        ranked["Display Model"] = ranked["model"].str.replace("_", " ", regex=False)
        if "overfit_gap" not in ranked.columns:
            ranked["overfit_gap"] = ranked["train_f1"] - ranked["test_f1"]
        if "model_size_mb" not in ranked.columns:
            ranked["model_size_mb"] = ranked["model_size_bytes"] / (1024 * 1024)

        # Top 2 summary banner cards
        top1 = ranked.iloc[0]
        card1, card2 = st.columns(2)
        with card1:
            st.success(
                f"🏆 **Champion: {top1['Display Model']}**\n\n"
                f"CV F1: `{top1['cv_f1']:.4f}` · Test F1: `{top1['test_f1']:.4f}` · "
                f"Acc: `{top1['test_accuracy']:.4f}` · Prec: `{top1['test_precision']:.4f}` · "
                f"Rec: `{top1['test_recall']:.4f}` · Size: `{top1['model_size_mb']:.2f} MB`"
            )
        if len(ranked) > 1:
            top2 = ranked.iloc[1]
            with card2:
                st.info(
                    f"🥈 **Runner-Up: {top2['Display Model']}**\n\n"
                    f"CV F1: `{top2['cv_f1']:.4f}` · Test F1: `{top2['test_f1']:.4f}` · "
                    f"Acc: `{top2['test_accuracy']:.4f}` · Prec: `{top2['test_precision']:.4f}` · "
                    f"Rec: `{top2['test_recall']:.4f}` · Size: `{top2['model_size_mb']:.2f} MB`"
                )

        # Ranked comparison table
        table_cols = {
            "Rank": ranked["Rank"],
            "Standing": ranked["Standing"],
            "Model": ranked["Display Model"],
            "Training F1": ranked["train_f1"].round(4),
            "Testing F1": ranked["test_f1"].round(4),
            "Accuracy": ranked["test_accuracy"].round(4),
            "Precision": ranked["test_precision"].round(4),
            "Recall": ranked["test_recall"].round(4),
            "Overfit gap": ranked["overfit_gap"].round(4),
            "CV F1": ranked["cv_f1"].round(4),
            "Size (MB)": ranked["model_size_mb"].round(3),
        }
        if "multi_criteria_score" in ranked.columns:
            table_cols["Score"] = ranked["multi_criteria_score"].round(3)

        table_df = pd.DataFrame(table_cols)
        st.dataframe(table_df, hide_index=True, width="stretch")

        # 3 visual benchmark charts
        models_labels = ranked["Display Model"].tolist()
        x = np.arange(len(models_labels))
        ch1, ch2, ch3 = st.columns(3)

        with ch1:
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            w = 0.36
            ax.bar(x - w / 2, ranked["train_f1"], width=w, label="Training F1", color="#1f77b4")
            ax.bar(x + w / 2, ranked["test_f1"], width=w, label="Testing F1", color="#ff7f0e")
            ax.set_title("F1 (train vs test)", fontsize=11, fontweight="bold")
            ax.set_ylim(0, 1.05)
            ax.set_xticks(x)
            ax.set_xticklabels(models_labels, rotation=20, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8, loc="upper right")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with ch2:
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            w = 0.26
            ax.bar(x - w, ranked["test_accuracy"], width=w, label="Accuracy", color="#2ca02c")
            ax.bar(x, ranked["test_precision"], width=w, label="Precision", color="#1f77b4")
            ax.bar(x + w, ranked["test_recall"], width=w, label="Recall", color="#ff7f0e")
            ax.set_title("Metrics (higher is better)", fontsize=11, fontweight="bold")
            ax.set_ylim(0, 1.05)
            ax.set_xticks(x)
            ax.set_xticklabels(models_labels, rotation=20, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8, loc="upper right")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with ch3:
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            ax.bar(x, ranked["overfit_gap"], width=0.5, color="#d62728")
            ax.axhline(0, color="#475569", linewidth=0.8)
            ax.set_title("Overfit gap", fontsize=11, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(models_labels, rotation=20, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
    elif metrics:
        st.write("Summary metrics from `reports/metrics.json`:")
        st.json(metrics)
    else:
        st.info("Run `dvc repro` to generate comparison metrics.")

    if training_summary:
        with st.expander("Optuna Hyperparameters & Training Summary"):
            st.json(training_summary)

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Monitoring production inputs against the reference training dataset using the "
        "**Kolmogorov-Smirnov (KS) two-sample test** (`p-value < 0.05` and `KS ≥ 0.22`)."
    )

    col_btn1, col_btn2, _ = st.columns([1.2, 1.8, 3])
    with col_btn1:
        run_check = st.button("Run Drift Check", type="primary")
    with col_btn2:
        if st.button("🔄 Reset Logs to Baseline"):
            generate_sample_inferences(n_samples=50, drift=False, log_path=INFERENCE_LOG_PATH)
            st.rerun()

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production records logged:** `{len(log_df)}`")

        if run_check or len(log_df) >= 5:
            raw_fallback = BASE_DIR / "data" / "raw" / "hotel_bookings.csv"
            ref_path = REFERENCE_DATA_PATH if REFERENCE_DATA_PATH.exists() else raw_fallback
            if ref_path.exists():
                ref_df = pd.read_csv(ref_path).drop_duplicates()
                report = analyze_drift(ref_df, log_df)

                status_color = "red" if report["dataset_drift_detected"] else "green"
                status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

                st.markdown(f"#### Status: :{status_color}[{status_msg}]")
                st.write(
                    f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                    f"({report['drift_share_pct']}%)"
                )

                drift_rows = []
                for feat, d in report["features"].items():
                    drift_rows.append({
                        "Feature": feat,
                        "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                        "p-value": round(d["p_value"], 4),
                        "KS Statistic": round(d["ks_statistic"], 4),
                        "Reference Mean": round(d["reference_mean"], 2),
                        "Production Mean": round(d["current_mean"], 2),
                        "Mean Shift": round(d["mean_shift"], 2),
                    })
                st.dataframe(pd.DataFrame(drift_rows), width="stretch")
            else:
                st.info(
                    "Reference training dataset (`data/processed/train.csv`) is not available "
                    "in this environment to compute KS drift statistics."
                )

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10), width="stretch")
    else:
        st.info(
            "No production inferences logged yet. Head over to the 'Live Inference' tab "
            "to submit predictions or run `python -m src.monitor_drift --generate-sample-data`."
        )
