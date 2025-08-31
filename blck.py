import streamlit as st
import hashlib
import json
import time

# -----------------------------
# Blockchain Class
# -----------------------------
class Block:
    def __init__(self, index, timestamp, data, prev_hash):
        self.index = index
        self.timestamp = timestamp
        self.data = data
        self.prev_hash = prev_hash
        self.hash = self.calculate_hash()

    def calculate_hash(self):
        block_string = json.dumps({
            "index": self.index,
            "timestamp": self.timestamp,
            "data": self.data,
            "prev_hash": self.prev_hash
        }, sort_keys=True).encode()
        return hashlib.sha256(block_string).hexdigest()

class Blockchain:
    def __init__(self):
        self.chain = [self.create_genesis_block()]

    def create_genesis_block(self):
        return Block(0, time.ctime(), {"message": "Genesis Block"}, "0")

    def get_latest_block(self):
        return self.chain[-1]

    def add_block(self, data):
        prev_block = self.get_latest_block()
        new_block = Block(len(self.chain), time.ctime(), data, prev_block.hash)
        self.chain.append(new_block)

    def is_chain_valid(self):
        for i in range(1, len(self.chain)):
            curr = self.chain[i]
            prev = self.chain[i - 1]

            if curr.hash != curr.calculate_hash():
                return False
            if curr.prev_hash != prev.hash:
                return False
        return True

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Tamper-Proof Blockchain Ledger", layout="wide")
st.title("📦 Blockchain-Backed Inventory & Sensor Ledger")

# Initialize blockchain in session state
if "blockchain" not in st.session_state:
    st.session_state.blockchain = Blockchain()

blockchain = st.session_state.blockchain

# Sidebar for adding new transactions
st.sidebar.header("Add a Transaction")
item_id = st.sidebar.text_input("Item ID", "item_123")
action = st.sidebar.selectbox("Action", ["scan", "misplaced", "restock_alert", "sensor_anomaly"])
location = st.sidebar.text_input("Location", "Warehouse A - Shelf 5")
quantity = st.sidebar.number_input("Quantity", min_value=0, value=5)
temp = st.sidebar.number_input("Temperature (°C)", value=22.5)
humidity = st.sidebar.number_input("Humidity (%)", value=60)

if st.sidebar.button("Add to Blockchain"):
    data = {
        "item_id": item_id,
        "action": action,
        "location": location,
        "quantity": quantity,
        "sensor_data": {"temperature": temp, "humidity": humidity}
    }
    blockchain.add_block(data)
    st.sidebar.success("Transaction added as new block ✅")

# Main area: Show Blockchain Ledger
st.subheader("📜 Blockchain Ledger")
for block in blockchain.chain:
    with st.expander(f"🔗 Block {block.index} | Hash: {block.hash[:10]}..."):
        st.json({
            "index": block.index,
            "timestamp": block.timestamp,
            "data": block.data,
            "prev_hash": block.prev_hash,
            "hash": block.hash
        })

# Validate blockchain integrity
if st.button("Check Blockchain Integrity"):
    if blockchain.is_chain_valid():
        st.success("✅ Blockchain is valid. No tampering detected.")
    else:
        st.error("❌ Blockchain integrity compromised!")
