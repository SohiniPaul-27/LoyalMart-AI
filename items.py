import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from datetime import datetime

# -----------------------------
# Optional: Vision Imports (YOLO/OpenCV)
# -----------------------------
ENABLE_VISION = True
try:
    from PIL import Image
    import cv2  # noqa: F401
    from ultralytics import YOLO
    VISION_READY = True
except Exception:
    VISION_READY = False
    ENABLE_VISION = False

st.set_page_config(page_title="LoyalMart AI – Ops Console", layout="wide")
st.title("🛒 LoyalMart AI – Ops Console")
st.caption("Inventory checks • Environmental monitoring • Misplacement detection • Route optimization")

# =========================================
# Sidebar – Uploads & Thresholds
# =========================================
st.sidebar.header("📤 Upload Data")
inv_file = st.sidebar.file_uploader("inventory.csv", type=["csv"])
sen_file = st.sidebar.file_uploader("sensors.csv", type=["csv"])
edge_file = st.sidebar.file_uploader("graph_edges.csv", type=["csv"])
node_file = st.sidebar.file_uploader("(Optional) graph_nodes.csv", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Settings")
# Simple environmental thresholds (tweak per your use-case)
temp_min = st.sidebar.number_input("Temp min (°C)", value=0.0)
temp_max = st.sidebar.number_input("Temp max (°C)", value=30.0)
hum_min  = st.sidebar.number_input("Humidity min (%)", value=20.0)
hum_max  = st.sidebar.number_input("Humidity max (%)", value=85.0)
co2_max  = st.sidebar.number_input("CO₂ max (ppm)", value=1000)
pm25_max = st.sidebar.number_input("PM2.5 max (µg/m³)", value=35)

st.sidebar.markdown("---")
algo = st.sidebar.selectbox("Routing Algorithm", ["Dijkstra", "A* (requires graph_nodes)"])
start_node = st.sidebar.text_input("Start node (e.g., ROBOT_DOCK or SHELF_A1)", value="ROBOT_DOCK")

st.sidebar.markdown("---")
st.sidebar.header("🔍 Vision (Optional)")
enable_vision_ui = st.sidebar.checkbox("Enable Vision tab (YOLO/OpenCV)", value=ENABLE_VISION)
model_name = st.sidebar.text_input("YOLO model", value="yolov8n.pt")

# =========================================
# Tabs
# =========================================
tab1, tab2, tab3, tab4 = st.tabs(["Inventory & Alerts", "Environment", "Routing", "Vision (optional)"])

# Helper to safely parse datetime
def parse_dt(x):
    try:
        return pd.to_datetime(x)
    except Exception:
        return pd.NaT

# Load frames
inv_df = pd.read_csv(inv_file) if inv_file else None
sen_df = pd.read_csv(sen_file) if sen_file else None
edges_df = pd.read_csv(edge_file) if edge_file else None
nodes_df = pd.read_csv(node_file) if node_file else None

# ===========================
# Tab 1: Inventory & Alerts
# ===========================
with tab1:
    st.subheader("📦 Inventory & Smart Alerts")

    if inv_df is None:
        st.info("Upload **inventory.csv** to see inventory status.")
    else:
        # Basic sanitation
        required_cols = {"item_id","item_name","category","expected_location","current_location","quantity","threshold","timestamp"}
        missing = required_cols - set(inv_df.columns)
        if missing:
            st.error(f"`inventory.csv` missing columns: {', '.join(sorted(missing))}")
        else:
            inv_df["timestamp"] = inv_df["timestamp"].apply(parse_dt)
            inv_df["quantity"] = pd.to_numeric(inv_df["quantity"], errors="coerce").fillna(0).astype(float)
            inv_df["threshold"] = pd.to_numeric(inv_df["threshold"], errors="coerce").fillna(0).astype(float)

            # Restock alerts
            restock_df = inv_df[inv_df["quantity"] < inv_df["threshold"]].copy()
            restock_df["restock_qty_suggested"] = (restock_df["threshold"] - restock_df["quantity"]).clip(lower=1).astype(int)

            # Misplacement alerts
            misplaced_df = inv_df[inv_df["current_location"] != inv_df["expected_location"]].copy()

            colA, colB, colC = st.columns(3)
            colA.metric("Total Items", f"{len(inv_df):,}")
            colB.metric("Restock Alerts", f"{len(restock_df):,}")
            colC.metric("Misplaced Items", f"{len(misplaced_df):,}")

            st.markdown("#### Inventory Table")
            st.dataframe(inv_df, use_container_width=True)

            st.markdown("#### 🔴 Restock Alerts")
            if restock_df.empty:
                st.success("No restock alerts. You're stocked well!")
            else:
                st.dataframe(restock_df[[
                    "item_id","item_name","category","current_location","quantity","threshold","restock_qty_suggested","timestamp"
                ]], use_container_width=True)

            st.markdown("#### 🟠 Misplaced Items")
            if misplaced_df.empty:
                st.success("No misplaced items detected. Locations consistent.")
            else:
                st.dataframe(misplaced_df[[
                    "item_id","item_name","category","expected_location","current_location","timestamp"
                ]], use_container_width=True)

# ===========================
# Tab 2: Environment
# ===========================
with tab2:
    st.subheader("🌱 Environmental Monitoring")

    if (sen_df is None) or (inv_df is None):
        st.info("Upload **sensors.csv** and **inventory.csv** to see environmental alerts.")
    else:
        needed = {"sensor_id","location","temperature","humidity","co2","pm25","timestamp"}
        miss = needed - set(sen_df.columns)
        if miss:
            st.error(f"`sensors.csv` missing columns: {', '.join(sorted(miss))}")
        else:
            # Use most recent reading per location
            sen_df["timestamp"] = sen_df["timestamp"].apply(parse_dt)
            sen_df = sen_df.sort_values("timestamp").dropna(subset=["timestamp"])
            latest_sensors = sen_df.groupby("location").tail(1).copy()

            # Flag threshold violations
            def env_flag(row):
                flags = []
                if not (temp_min <= float(row["temperature"]) <= temp_max): flags.append("TEMP")
                if not (hum_min  <= float(row["humidity"])    <= hum_max):  flags.append("HUM")
                if float(row["co2"])  > co2_max: flags.append("CO2")
                if float(row["pm25"]) > pm25_max: flags.append("PM2.5")
                return ", ".join(flags)

            latest_sensors["violations"] = latest_sensors.apply(env_flag, axis=1)

            st.markdown("#### Latest Sensor Readings by Location")
            st.dataframe(latest_sensors, use_container_width=True)

            st.markdown("#### ⚠️ Environmental Alerts (by inventory items at those locations)")
            # Join latest sensor per current_location to inventory items
            join = inv_df.merge(latest_sensors.add_prefix("env_"), left_on="current_location", right_on="env_location", how="left")
            alerts = join[(join["env_violations"].notna()) & (join["env_violations"] != "")]
            if alerts.empty:
                st.success("No environmental threshold violations affecting items.")
            else:
                st.dataframe(alerts[[
                    "item_id","item_name","category","current_location",
                    "env_temperature","env_humidity","env_co2","env_pm25","env_violations","env_timestamp"
                ]], use_container_width=True)

# ===========================
# Tab 3: Routing
# ===========================
with tab3:
    st.subheader("🗺️ Route Optimization")

    if edges_df is None:
        st.info("Upload **graph_edges.csv** to compute paths.")
    else:
        need_e = {"source","destination","weight"}
        if need_e - set(edges_df.columns):
            st.error("`graph_edges.csv` must have columns: source,destination,weight")
        else:
            G = nx.Graph()
            for _, r in edges_df.iterrows():
                G.add_edge(str(r["source"]), str(r["destination"]), weight=float(r["weight"]))

            if node_file and nodes_df is not None:
                if set(["node","x","y"]).issubset(nodes_df.columns):
                    node_pos = {str(r["node"]):(float(r["x"]), float(r["y"])) for _, r in nodes_df.iterrows()}
                else:
                    st.warning("`graph_nodes.csv` provided but missing columns node,x,y. A* will fall back to Dijkstra.")
                    node_pos = None
            else:
                node_pos = None

            # Choose a target (e.g., first misplaced or restock item)
            target_candidates = []
            if inv_df is not None:
                # prefer misplaced
                mis = inv_df[inv_df["current_location"] != inv_df["expected_location"]]
                if not mis.empty:
                    target_candidates = sorted(mis["current_location"].astype(str).unique())
                else:
                    # else use low-stock locations
                    low = inv_df[inv_df["quantity"] < inv_df["threshold"]]
                    target_candidates = sorted(low["current_location"].astype(str).unique())

            dest = st.selectbox("Destination node (e.g., shelf with issue)", target_candidates if target_candidates else list(G.nodes()))
            start = start_node

            if start not in G.nodes:
                st.warning(f"Start node '{start}' not in graph. Using first node in graph.")
                start = list(G.nodes())[0]

            if dest not in G.nodes:
                st.warning(f"Destination node '{dest}' not in graph. Choose another.")
            else:
                try:
                    if algo.startswith("A*") and node_pos is not None and start in node_pos and dest in node_pos:
                        # Euclidean heuristic
                        def h(u, v):
                            ux, uy = node_pos[u]; vx, vy = node_pos[v]
                            return ((ux-vx)**2 + (uy-vy)**2) ** 0.5
                        path = nx.astar_path(G, start, dest, heuristic=h, weight="weight")
                        cost = nx.path_weight(G, path, weight="weight")
                    else:
                        path = nx.dijkstra_path(G, start, dest, weight="weight")
                        cost = nx.path_weight(G, path, weight="weight")

                    st.success(f"Shortest path from **{start}** to **{dest}** (cost={cost:.2f}):")
                    st.code(" -> ".join(path))

                    # Draw graph
                    fig, ax = plt.subplots(figsize=(7, 5))
                    pos = node_pos if node_pos is not None else nx.spring_layout(G, seed=42)
                    nx.draw(G, pos, with_labels=True, node_size=600, font_size=8, ax=ax)
                    # highlight path
                    path_edges = list(zip(path, path[1:]))
                    nx.draw_networkx_nodes(G, pos, nodelist=path, node_color="#FFD54F", ax=ax)
                    nx.draw_networkx_edges(G, pos, edgelist=path_edges, width=3, edge_color="#FF6F00", ax=ax)
                    st.pyplot(fig)
                except nx.NetworkXNoPath:
                    st.error(f"No path found between {start} and {dest}.")

# ===========================
# Tab 4: Vision (optional)
# ===========================
with tab4:
    st.subheader("📷 Vision – Item Scan & Location Check (Optional)")

    if not enable_vision_ui:
        st.info("Enable the Vision tab from the sidebar to use this feature.")
    elif not VISION_READY:
        st.warning("Vision dependencies not installed or failed to import. Install `opencv-python`, `ultralytics`, and PyTorch to enable.")
    else:
        # Load YOLO on demand to keep app responsive
        @st.cache_resource
        def load_model(name):
            return YOLO(name)

        try:
            model = load_model(model_name)
            st.caption(f"YOLO model loaded: {model_name}")
        except Exception as e:
            st.error(f"Failed to load YOLO model: {e}")
            model = None

        uploaded_img = st.file_uploader("Upload an image from drone/handheld scanner", type=["jpg","jpeg","png"])
        expected_loc = st.text_input("Expected location (e.g., SHELF_B2)", value="")
        current_loc  = st.text_input("Claimed current location", value="")

        if uploaded_img and model:
            img = Image.open(uploaded_img)
            st.image(img, caption="Uploaded", use_container_width=True)

            # Run inference
            results = model.predict(img, verbose=False)
            names = model.names if hasattr(model, "names") else {}
            det_labels = []
            for r in results:
                for b in r.boxes:
                    cls_id = int(b.cls)
                    det_labels.append(names.get(cls_id, str(cls_id)))

            st.write("Detections:", det_labels if det_labels else "No labels")

            # Simple location conflict flag
            if expected_loc and current_loc:
                if expected_loc.strip() != current_loc.strip():
                    st.error(f"Misplaced: expected **{expected_loc}**, found at **{current_loc}**")
                else:
                    st.success("Location matches expected.")

            st.info("Tip: Map detected labels to your `inventory.csv` item_name to auto-verify placement.")

st.markdown("---")
st.caption("© LoyalMart AI – Demo console integrating inventory intelligence, sensors & routing.")
