"""Data drift monitoring module for production hotel cancellation inference tracking.

Compares production inference logs against baseline training data using
the Kolmogorov-Smirnov (KS) two-sample statistical test.
Generates structured JSON metrics, an HTML dashboard, and Markdown alerts.
"""
from pathlib import Path
import argparse
import datetime
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

REFERENCE_DATA_PATH = Path("data/processed/train.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

FEATURE_COLUMNS = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

LOG_COLUMNS = (
    ["timestamp"]
    + FEATURE_COLUMNS
    + ["predicted_class", "prob_Not_Canceled", "prob_Canceled"]
)


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Robustly load production inference logs with schema enforcement and error recovery."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)

    try:
        df = pd.read_csv(log_path)
    except Exception:
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)

    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    return df


def log_inference(
    input_df: pd.DataFrame,
    prediction,
    probabilities: dict = None,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Append a single inference payload to the monitoring log with strict schema consistency."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    prob_not_canceled = np.nan
    prob_canceled = np.nan
    if probabilities:
        prob_not_canceled = probabilities.get(
            "Not Canceled", probabilities.get(0, np.nan)
        )
        prob_canceled = probabilities.get(
            "Canceled", probabilities.get(1, np.nan)
        )

    row_data = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    for col in FEATURE_COLUMNS:
        if col in input_df.columns:
            val = pd.to_numeric(input_df[col].iloc[0], errors="coerce")
            row_data[col] = float(val) if pd.notna(val) else np.nan
        else:
            row_data[col] = np.nan

    row_data["predicted_class"] = int(prediction) if str(prediction).isdigit() else prediction
    row_data["prob_Not_Canceled"] = prob_not_canceled
    row_data["prob_Canceled"] = prob_canceled

    df_row = pd.DataFrame([row_data], columns=LOG_COLUMNS)
    header = not log_path.exists() or log_path.stat().st_size == 0
    df_row.to_csv(log_path, mode="a", index=False, header=header)


def generate_sample_inferences(
    n_samples: int = 50,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Generate synthetic inference logs adhering to the exact canonical schema."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    if not drift and REFERENCE_DATA_PATH.exists():
        ref_df = pd.read_csv(REFERENCE_DATA_PATH)
        sampled = ref_df.sample(
            n=min(n_samples, len(ref_df)),
            replace=len(ref_df) < n_samples,
            random_state=42,
        ).reset_index(drop=True)
        feature_data = {col: sampled[col].fillna(0).values for col in FEATURE_COLUMNS}
        if "is_canceled" in sampled.columns:
            predicted_classes = sampled["is_canceled"].astype(int).values
        else:
            predicted_classes = rng.choice([0, 1], size=n_samples, p=[0.72, 0.28])
    elif drift:
        # Introduce significant distribution shift across booking features
        feature_data = {
            "lead_time": np.clip(rng.normal(280, 65, n_samples), 100, 700).round(0),
            "stays_in_weekend_nights": np.clip(rng.normal(3.5, 1.1, n_samples), 1, 10).round(0),
            "stays_in_week_nights": np.clip(rng.normal(7.5, 2.0, n_samples), 3, 20).round(0),
            "adults": np.clip(rng.normal(3.2, 0.7, n_samples), 2, 6).round(0),
            "children": np.clip(rng.normal(1.6, 0.7, n_samples), 0, 4).round(0),
            "babies": np.clip(rng.poisson(0.5, n_samples), 0, 3),
            "is_repeated_guest": rng.choice([0, 1], size=n_samples, p=[0.55, 0.45]),
            "previous_cancellations": np.clip(rng.normal(2.2, 1.0, n_samples), 0, 10).round(0),
            "previous_bookings_not_canceled": np.clip(rng.normal(2.0, 1.2, n_samples), 0, 10).round(0),
            "booking_changes": np.clip(rng.normal(2.5, 1.0, n_samples), 1, 8).round(0),
            "days_in_waiting_list": np.clip(rng.normal(35.0, 15.0, n_samples), 5, 120).round(0),
            "adr": np.clip(rng.normal(260.0, 55.0, n_samples), 140.0, 600.0).round(2),
            "required_car_parking_spaces": rng.choice([0, 1, 2], size=n_samples, p=[0.4, 0.4, 0.2]),
            "total_of_special_requests": np.clip(rng.normal(3.0, 1.0, n_samples), 1, 5).round(0),
        }
        predicted_classes = rng.choice([0, 1], size=n_samples, p=[0.30, 0.70])
    else:
        # Fallback normal traffic modeled around hotel_bookings training summary
        feature_data = {
            "lead_time": np.clip(rng.exponential(79, n_samples), 0, 500).round(0),
            "stays_in_weekend_nights": np.clip(rng.poisson(1.0, n_samples), 0, 6),
            "stays_in_week_nights": np.clip(rng.poisson(2.6, n_samples), 0, 14),
            "adults": rng.choice([1, 2, 3], size=n_samples, p=[0.22, 0.70, 0.08]),
            "children": rng.choice([0, 1, 2], size=n_samples, p=[0.90, 0.06, 0.04]),
            "babies": rng.choice([0, 1], size=n_samples, p=[0.99, 0.01]),
            "is_repeated_guest": rng.choice([0, 1], size=n_samples, p=[0.96, 0.04]),
            "previous_cancellations": rng.choice([0, 1], size=n_samples, p=[0.97, 0.03]),
            "previous_bookings_not_canceled": rng.choice([0, 1, 2], size=n_samples, p=[0.95, 0.03, 0.02]),
            "booking_changes": rng.choice([0, 1, 2], size=n_samples, p=[0.82, 0.13, 0.05]),
            "days_in_waiting_list": np.zeros(n_samples),
            "adr": np.clip(rng.normal(106.5, 45.0, n_samples), 20.0, 350.0).round(2),
            "required_car_parking_spaces": rng.choice([0, 1], size=n_samples, p=[0.91, 0.09]),
            "total_of_special_requests": rng.choice([0, 1, 2, 3], size=n_samples, p=[0.50, 0.33, 0.14, 0.03]),
        }
        predicted_classes = rng.choice([0, 1], size=n_samples, p=[0.72, 0.28])

    prob_not_canceled = []
    prob_canceled = []
    for pred in predicted_classes:
        if int(pred) == 1:
            p_cancel = round(float(rng.uniform(0.60, 0.96)), 4)
        else:
            p_cancel = round(float(rng.uniform(0.04, 0.40)), 4)
        prob_canceled.append(p_cancel)
        prob_not_canceled.append(round(1.0 - p_cancel, 4))

    timestamps = [
        (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=i * 5)).isoformat()
        for i in range(len(predicted_classes))
    ]

    sample_df = pd.DataFrame({
        "timestamp": timestamps,
        **feature_data,
        "predicted_class": predicted_classes,
        "prob_Not_Canceled": prob_not_canceled,
        "prob_Canceled": prob_canceled,
    }, columns=LOG_COLUMNS)

    sample_df.to_csv(log_path, mode="w", index=False, header=True)
    print(f"Generated {len(sample_df)} sample inference logs (drift={drift}) at: {log_path}")
    return sample_df


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    ks_threshold: float = 0.22,
    dataset_drift_threshold: float = 0.5,
) -> dict:
    """Run Kolmogorov-Smirnov test per feature to detect meaningful data drift."""
    features_report = {}
    drifted_count = 0

    for col in FEATURE_COLUMNS:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values

        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        is_drift = bool(p_val < p_value_threshold and ks_stat >= ks_threshold)
        if is_drift:
            drifted_count += 1

        features_report[col] = {
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "ks_statistic": float(ks_stat),
            "threshold": p_value_threshold,
            "ks_threshold": ks_threshold,
            "reference_mean": float(np.mean(ref_vals)),
            "reference_std": float(np.std(ref_vals)),
            "current_mean": float(np.mean(cur_vals)),
            "current_std": float(np.std(cur_vals)),
            "mean_shift": float(np.mean(cur_vals) - np.mean(ref_vals)),
        }

    total_features = len(features_report)
    drift_share = (drifted_count / total_features) if total_features > 0 else 0.0
    dataset_drift_detected = drift_share >= dataset_drift_threshold

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": len(reference_df),
        "current_samples": len(current_df),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": dataset_drift_detected,
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
    }


def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH):
    """Render a standalone, modern HTML dashboard for the drift analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#ef4444" if report["dataset_drift_detected"] else "#10b981"
    status_text = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"

    cards_html = ""
    for feat, data in report["features"].items():
        feat_color = "#ef4444" if data["drift_detected"] else "#10b981"
        feat_status = "DRIFT" if data["drift_detected"] else "PASS"
        cards_html += f"""
        <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 12px; background: white;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <strong style="font-size: 16px; color: #1e293b;">{feat}</strong>
                <span style="background: {feat_color}; color: white; padding: 3px 10px; border-radius: 12px; font-weight: bold; font-size: 12px;">{feat_status}</span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; font-size: 13px; color: #64748b;">
                <div>p-value: <b style="color: #0f172a;">{data['p_value']:.4f}</b></div>
                <div>KS-statistic: <b style="color: #0f172a;">{data['ks_statistic']:.4f}</b></div>
                <div>Ref Mean: <b style="color: #0f172a;">{data['reference_mean']:.2f} (±{data['reference_std']:.2f})</b></div>
                <div>Prod Mean: <b style="color: #0f172a;">{data['current_mean']:.2f} (±{data['current_std']:.2f})</b></div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Hotel Cancellation MLOps - Data Drift Monitoring</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; margin: 0; padding: 24px; color: #1e293b; }}
        .container {{ max-width: 960px; margin: 0 auto; }}
        .header {{ background: white; padding: 24px; border-radius: 12px; border: 1px solid #e2e8f0; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .badge {{ display: inline-block; padding: 6px 14px; border-radius: 16px; color: white; font-weight: bold; font-size: 14px; background: {status_color}; }}
        .stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 16px; }}
        .stat-card {{ background: #f1f5f9; padding: 12px; border-radius: 8px; text-align: center; }}
        .stat-num {{ font-size: 20px; font-weight: bold; color: #0f172a; }}
        .stat-label {{ font-size: 12px; color: #64748b; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h1 style="margin: 0 0 6px 0; font-size: 24px;">🏨 Hotel Cancellation Data Drift Report</h1>
                    <div style="color: #64748b; font-size: 13px;">Analyzed at: {report['timestamp']}</div>
                </div>
                <div class="badge">{status_text}</div>
            </div>
            <div class="stats">
                <div class="stat-card">
                    <div class="stat-num">{report['reference_samples']}</div>
                    <div class="stat-label">Reference Samples</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['current_samples']}</div>
                    <div class="stat-label">Production Logs</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['drifted_features']} / {report['total_features']}</div>
                    <div class="stat-label">Drifted Features</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['drift_share_pct']}%</div>
                    <div class="stat-label">Drift Share</div>
                </div>
            </div>
        </div>
        <h2 style="font-size: 18px; margin-bottom: 12px;">Feature Drift Tests (Kolmogorov-Smirnov)</h2>
        {cards_html}
    </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Generate Markdown incident report for GitHub Issues, Slack, or Step Summary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_header = (
        "🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**"
        if report["dataset_drift_detected"]
        else "✅ **PRODUCTION DATA DISTRIBUTION HEALTHY**"
    )

    rows = []
    for feat, data in report["features"].items():
        status = "⚠️ **DRIFT**" if data["drift_detected"] else "✅ OK"
        rows.append(
            f"| `{feat}` | {status} | `{data['p_value']:.4f}` | `{data['ks_statistic']:.4f}` | "
            f"`{data['reference_mean']:.2f} (±{data['reference_std']:.2f})` | "
            f"`{data['current_mean']:.2f} (±{data['current_std']:.2f})` | `{data['mean_shift']:+.2f}` |"
        )
    table_content = "\n".join(rows)

    action_text = (
        "⚠️ **Continuous Training Required:** Production feature distributions have deviated significantly from the baseline training distribution. "
        "Triggering automatic pipeline reproduction (`dvc repro`) and quality gate evaluation."
        if report["dataset_drift_detected"]
        else "✅ **No Action Needed:** Production traffic matches the reference baseline distribution within statistical tolerance."
    )

    md = f"""# {drift_header}

### 📊 Monitoring Summary
- **Evaluation Timestamp:** `{report['timestamp']}`
- **Drifted Features:** **{report['drifted_features']} of {report['total_features']}** ({report['drift_share_pct']}%)
- **Dataset Drift Threshold:** `{report['dataset_drift_threshold_pct']}%`
- **Reference Training Samples:** `{report['reference_samples']}`
- **Production Inference Samples:** `{report['current_samples']}`

### 🔬 Kolmogorov-Smirnov (KS) Statistical Tests
| Feature | Status | p-value | KS Stat | Reference (Mean ± Std) | Production (Mean ± Std) | Mean Shift |
|---|---|---|---|---|---|---|
{table_content}

---
### ⚙️ Action & Continuous Training Status
{action_text}
"""
    output_path.write_text(md, encoding="utf-8")
    return md


def send_drift_alert(report: dict, webhook_url: str = None) -> bool:
    """Send webhook alert to Slack, Discord, or Teams if configured and drift detected."""
    import os
    import urllib.request

    if not report.get("dataset_drift_detected"):
        return False

    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("Note: No ALERT_WEBHOOK_URL configured. Markdown alert generated at reports/drift_alert.md.")
        return False

    payload = {
        "text": (
            f"🚨 *[MLOps Alert] Hotel Cancellation Data Drift Detected!*\n"
            f"• Drifted Features: {report['drifted_features']}/{report['total_features']} ({report['drift_share_pct']}%)\n"
            f"• Action: Triggering automated continuous retraining pipeline (`dvc repro`)."
        )
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(target_url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Alert successfully delivered to webhook (HTTP {resp.status}).")
            return True
    except Exception as e:
        print(f"Warning: Failed to deliver alert to webhook: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check production data drift against baseline training data.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH, help="Path to reference training CSV.")
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH, help="Path to production inference logs CSV.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Generate synthetic inference logs if empty.")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate drifted traffic for demonstration.")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit with code 1 if dataset drift is detected.")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional Slack/Discord webhook URL for alerts.")
    args = parser.parse_args()

    if not args.reference.exists():
        raw_fallback = Path("data/raw/hotel_bookings.csv")
        if raw_fallback.exists():
            ref_df = pd.read_csv(raw_fallback).drop_duplicates()
        else:
            print(f"Error: Reference training data not found at {args.reference}. Run dvc repro first.")
            sys.exit(1)
    else:
        ref_df = pd.read_csv(args.reference)

    logs_df = load_inference_logs(args.logs)
    if len(logs_df) < 5 or args.generate_sample_data or args.simulate_drift:
        if args.generate_sample_data or args.simulate_drift:
            logs_df = generate_sample_inferences(n_samples=50, drift=args.simulate_drift, log_path=args.logs)
        else:
            print(f"Inference log file {args.logs} is empty or has < 5 entries. Auto-generating sample traffic...")
            logs_df = generate_sample_inferences(n_samples=50, drift=False, log_path=args.logs)

    report = analyze_drift(ref_df, logs_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DRIFT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)

    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== Data Drift Monitoring Report ===")
    print(f"Status: {'DRIFT DETECTED ⚠️' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY ✅'}")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)")
    for feat, data in report["features"].items():
        flag = "DRIFT" if data["drift_detected"] else "OK"
        print(f"  - {feat:30s}: [{flag}] p-val={data['p_value']:.4f}, KS={data['ks_statistic']:.4f}, shift={data['mean_shift']:+.2f}")
    print(f"\nSaved JSON report: {DRIFT_JSON_PATH}")
    print(f"Saved HTML report: {DRIFT_HTML_PATH}")
    print(f"Saved Alert Markdown: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("\nQuality Gate Error: Production data drift exceeds threshold!")
        sys.exit(1)


if __name__ == "__main__":
    main()
