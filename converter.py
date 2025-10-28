import json
import pandas as pd

# ---------- Step 1: Load your JSON ----------
with open("mock_transactions.json", "r") as f:
    data = json.load(f)

# Ensure data is a list
if isinstance(data, dict):
    data = data.get("transactions", [])

# ---------- Step 2: Flatten ----------
flat_records = []
for entry in data:
    tx = entry.get("transaction") or {}
    ben = entry.get("beneficiary") or {}  # <-- this handles None properly
    coords = tx.get("coordinates") or {}

    flat_records.append({
        "transaction_id": tx.get("transaction_id"),
        "date": tx.get("date"),
        "amount": tx.get("amount"),
        "description": tx.get("description"),
        "category": tx.get("category"),
        "merchant": tx.get("merchant"),
        "type": tx.get("type"),
        "status": tx.get("status"),
        "account_number": tx.get("account_number"),
        "latitude": coords.get("latitude"),
        "longitude": coords.get("longitude"),
        "beneficiary_id": ben.get("beneficiary_id"),
        "beneficiary_name": ben.get("name"),
        "beneficiary_account": ben.get("account_number"),
        "beneficiary_bank": ben.get("bank_name"),
        "beneficiary_frequency": ben.get("frequency"),
    })

# ---------- Step 3: Convert to DataFrame ----------
df = pd.DataFrame(flat_records)

# ---------- Step 4: Save to CSV ----------
df.to_csv("flattened_transactions.csv", index=False)

print("Flattened data saved to flattened_transactions.csv")
print(df.head())
