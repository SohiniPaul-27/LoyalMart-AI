import streamlit as st
import pandas as pd
import random
import matplotlib.pyplot as plt

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

st.title("🛒 LoyalMart AI")

csv_path = st.file_uploader("Upload Kaggle CSV", type=["csv"])

if csv_path:
    df = load_data(csv_path)
    st.subheader("📊 Raw data sample")
    st.dataframe(df.head())

    # Example filters (adjust columns to your CSV)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        date_range = st.date_input(
            "📅 Filter by date range", 
            value=(df["timestamp"].min().date(), df["timestamp"].max().date())
        )
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        filtered = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]
    else:
        filtered = df

    st.subheader("📋 Filtered data")
    st.dataframe(filtered)

    # Summary stats
    st.subheader("📈 Summary statistics")
    st.write(filtered.describe(include="all"))

    # Download modified version
    if st.button("💾 Download filtered as CSV"):
        st.download_button(
            "Click to download",
            filtered.to_csv(index=False),
            file_name="filtered.csv",
            mime="text/csv"
        )

    # -------------------------------------------------
    # 🎡 Spin the Wheel Module
    # -------------------------------------------------
    st.subheader("🎡 Spin the Wheel")

    # User chooses column from CSV to spin from
    column_choice = st.selectbox("Choose column to spin from", df.columns)

    if column_choice:
        options = df[column_choice].dropna().unique().tolist()

        if st.button("Spin Now!"):
            winner = random.choice(options)

            # Create pie chart
            fig, ax = plt.subplots()
            ax.pie([1] * len(options), labels=options, startangle=90)
            ax.set_title("🎡 Spin the Wheel")

            st.pyplot(fig)
            st.success(f"🎉 The wheel landed on: **{winner}**")
