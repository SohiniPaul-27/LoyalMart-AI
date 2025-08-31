# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

# ----------------------------
# Load Data
# ----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("stocks.csv")

df = load_data()

st.title("🛒 LoyalMart AI – Inventory & Demand Prediction")
st.markdown("Smart Inventory with **AI Demand Prediction** + **Multi-Warehouse View**")

# ----------------------------
# Sidebar Filters
# ----------------------------
st.sidebar.header("🔎 Filters")
warehouse_filter = st.sidebar.multiselect("Select Warehouse(s):", options=df["warehouse"].unique(), default=df["warehouse"].unique())
category_filter = st.sidebar.multiselect("Select Category:", options=df["category"].unique(), default=df["category"].unique())

filtered_df = df[(df["warehouse"].isin(warehouse_filter)) & (df["category"].isin(category_filter))]

# ----------------------------
# Show Data Overview
# ----------------------------
st.subheader("📦 Inventory Overview")
st.dataframe(filtered_df.head(20))

# ----------------------------
# Multi-Warehouse Stock Levels
# ----------------------------
st.subheader("🏭 Multi-Warehouse Stock Levels")

stock_summary = filtered_df.groupby("warehouse")["stock_level"].sum().reset_index()

fig, ax = plt.subplots()
ax.bar(stock_summary["warehouse"], stock_summary["stock_level"])
ax.set_ylabel("Stock Level")
ax.set_title("Stock by Warehouse")
st.pyplot(fig)

# ----------------------------
# Demand Prediction (AI)
# ----------------------------
st.subheader("📈 AI-Based Demand Prediction")

# Prepare features for ML model
df["date"] = pd.to_datetime(df["date"])
df["day"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year

X = df[["day", "month", "year", "stock_level"]]
y = df["units_sold"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
error = np.sqrt(mean_squared_error(y_test, y_pred))

st.write(f"✅ Model trained with RMSE: **{error:.2f} units**")

# Prediction UI
st.subheader("🔮 Predict Future Demand")
input_day = st.number_input("Day", min_value=1, max_value=31, value=1)
input_month = st.number_input("Month", min_value=1, max_value=12, value=8)
input_year = st.number_input("Year", min_value=2025, max_value=2030, value=2025)
input_stock = st.number_input("Current Stock Level", min_value=0, value=200)

prediction = model.predict([[input_day, input_month, input_year, input_stock]])[0]
st.success(f"📊 Predicted Units Sold: **{prediction:.0f}**")

# ----------------------------
# Category-Wise Trend
# ----------------------------
st.subheader("📊 Category-Wise Sales Trends")

category_sales = filtered_df.groupby("category")["units_sold"].sum().reset_index()

fig2, ax2 = plt.subplots()
ax2.bar(category_sales["category"], category_sales["units_sold"], color="orange")
ax2.set_ylabel("Units Sold")
ax2.set_title("Sales by Category")
st.pyplot(fig2)

# ----------------------------
# End
# ----------------------------
st.markdown("⚡ Powered by **LoyalMart AI** – Smarter Inventory for the Future!")
