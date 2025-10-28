import json
import pandas as pd

# --- Load JSON file ---
with open('final_transactions.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

# --- Flatten nested JSON ---
df = pd.json_normalize(data, sep='.')

# --- Clean up column names ---
df.columns = [col.split('.')[-1] for col in df.columns]

# --- Preview flattened data ---
print("Preview of flattened data:")
print(df.head())

# --- Save to CSV ---
df.to_csv('flattened_transactions.csv', index=False)
print("Flattened JSON saved to 'flattened_transactions.csv'")
