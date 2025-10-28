# config.py
import pandas as pd
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# API key setup
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Model name
groq_model_name = "llama-3.3-70b-versatile"

# Load JSON
try:
    TRANSACTIONS_DF = pd.read_json("final_transactions.json")
except Exception:
    TRANSACTIONS_DF = pd.DataFrame()