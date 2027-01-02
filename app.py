"""Retail customer segmentation app (K-Means on RFM features).

Needs segmenter.joblib (saved from the Colab notebook) in the same folder.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

FEATURES = ["Recency", "Frequency", "Monetary"]
ACTIONS = {
    "Champion": "Reward them: early access and loyalty perks.",
    "Recent Low Spender": "Upsell with bundles and product recommendations.",
    "At Risk": "Send a win-back offer before they drift further.",
    "Hibernating": "Use low-cost email only. Don't overspend here.",
}

st.set_page_config(page_title="Customer Segmenter", page_icon="🛍️")


@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).parent / "segmenter.joblib")


def segment(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the same log transform and scaling as training, then predict."""
    bundle = load_bundle()
    X = bundle["scaler"].transform(np.log1p(data[FEATURES]))
    out = data.copy()
    out["Segment"] = [bundle["names"][c] for c in bundle["model"].predict(X)]
    out["Action"] = out["Segment"].map(ACTIONS)
    return out


st.title("Customer Segmenter")
st.write("Find out which group a customer belongs to and what to do next.")

single, batch = st.tabs(["One customer", "Upload a CSV"])

with single:
    recency = st.number_input("Days since last purchase", min_value=1, value=30)
    frequency = st.number_input("Number of orders", min_value=1, value=3)
    monetary = st.number_input("Total spent (£)", min_value=0.01, value=800.0)
    if st.button("Find segment", type="primary"):
        row = pd.DataFrame([[recency, frequency, monetary]], columns=FEATURES)
        result = segment(row).iloc[0]
        st.subheader(result["Segment"])
        st.info(result["Action"])

        bundle = load_bundle()
        logged = np.log1p(row[FEATURES])
        scaled = bundle["scaler"].transform(logged)
        distances = bundle["model"].transform(scaled)[0]

        st.subheader("How the segment was chosen")
        st.write("Step 1: log transform the input, then scale it.")
        st.dataframe(
            pd.DataFrame(
                [row.iloc[0], logged.iloc[0], scaled[0]],
                index=["Your input", "After log", "After scaling"],
                columns=FEATURES,
            ).round(2)
        )
        st.write("Step 2: measure the distance to each cluster centre. The nearest one wins.")
        table = pd.DataFrame(
            {
                "Segment": [bundle["names"][i] for i in range(len(distances))],
                "Distance": distances.round(2),
            }
        ).sort_values("Distance")
        st.dataframe(table, hide_index=True)

with batch:
    st.write("The CSV needs these columns: Recency, Frequency, Monetary.")
    file = st.file_uploader("Choose a CSV file", type="csv")
    if file:
        try:
            data = pd.read_csv(file)
            missing = [c for c in FEATURES if c not in data.columns]
            if missing:
                st.error(f"Add these columns and upload again: {', '.join(missing)}")
                st.stop()
            data[FEATURES] = data[FEATURES].apply(pd.to_numeric, errors="coerce")
            valid = data[(data[FEATURES] > 0).all(axis=1)]
            if valid.empty:
                st.error("No usable rows. All three values must be numbers above 0.")
                st.stop()
            if len(valid) < len(data):
                st.warning(f"Skipped {len(data) - len(valid)} rows with missing or non-positive values.")
            result = segment(valid)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
            st.error("Couldn't read that file. Save it as a UTF-8 CSV and try again.")
            st.stop()

        st.subheader("Customers per segment")
        st.bar_chart(result["Segment"].value_counts())
        st.dataframe(result, hide_index=True)
        st.download_button(
            "Download results",
            result.to_csv(index=False),
            "segmented_customers.csv",
            "text/csv",
        )
