import re
import json
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from groq import Groq
import logging
from datetime import datetime 
from collections import Counter
from pydantic_ai.models.groq import GroqModel
import os
import asyncio
from pydantic import BaseModel, Field, ValidationError
from typing import Optional, List
from pydantic_ai import Agent

# -----------------------------------------------------------
# Setup
# -----------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# NOTE: Use environment variables for API keys in production!
# For local testing, you can keep this, but it's not secure.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# -----------------------------
# Setup Groq model + Agent
# -----------------------------
# Global setup for reusable components. 
# NOTE: The agent itself will be instantiated per-request for robustness.
groq_model_name = "llama-3.1-8b-instant"

class Beneficiary(BaseModel):
    recipientName: str
    recipientBank: str
    recipientBankCode: int

class SingleCustomerRecommendation(BaseModel):
    action: Optional[str] = None # "bill_payment" | "internet" | "airtime" | "transfer" | None
    description: str
    amount: int = 0
    beneficiary: Optional[Beneficiary] = None
    merchant: Optional[str] = None

class CustomerRecommendationsOutput(BaseModel):
    recommendations: List[SingleCustomerRecommendation]

class RMStrategicRecommendation(BaseModel):
    action: Optional[str] = None
    description: str
    amount: int = 0
    beneficiary: Optional[Beneficiary] = None
    merchant: Optional[str] = None

class RMStrategicOutput(BaseModel):
    rationale: str
    recommendations: List[RMStrategicRecommendation]

# This schema is for the internal data summarization step
class TransactionSummary(BaseModel):
    customer_id: str
    patterns_detected: List[dict] # The patterns can be varied, so dict is fine

def smart_summarize_transactions(df: pd.DataFrame, customer_id: str):
    
    # Normalise column names
    df.columns = [re.sub(r"\s+", "_", c.strip().lower()) for c in df.columns]

    # Find customer ID column
    cust_cols = ["customer_id", "customerid", "account_id", "customer_ref", "account_number"]
    cust_col = next((col for col in cust_cols if col in df.columns), None)

    if not cust_col:
        raise ValueError(f"Customer ID column not found. Available: {list(df.columns)}")

    # Filter data for the customer
    df[cust_col] = df[cust_col].astype(str)
    customer_data = df[df[cust_col].str.lower() == str(customer_id).lower()].copy()

    if customer_data.empty:
        available_customers = df[cust_col].unique()[:10]
        raise ValueError(f"Customer '{customer_id}' not found. Available: {list(available_customers)}")
    
    # after filtering
    customer_data = df[df[cust_col].str.lower() == str(customer_id).lower()].copy()

    # Pick important columns
    amount_cols = [c for c in customer_data.columns if any(t in c for t in ["amount", "value", "credit", "debit"])]
    desc_cols = [c for c in customer_data.columns if any(t in c for t in ["description", "narration", "detail", "merchant", "payee", "payer"])]
    date_cols = [c for c in customer_data.columns if "date" in c]

    amount_col = amount_cols[0] if amount_cols else None
    desc_col = desc_cols[0] if desc_cols else None
    date_col = date_cols[0] if date_cols else None

    reduced = customer_data[[c for c in [amount_col, desc_col, date_col] if c]].copy()
    reduced = reduced.dropna().head(120)

    transactions_sample = reduced.to_dict(orient="records")

    # Build Groq prompt for summarization
    prompt = f"""
    You are a financial data analyst.
    Analyse the customer's transactions (date, amount, description) in detail.
    
    - Identify recurring merchants or bill types.
    - Detect inflow vs outflow balance and magnitude.
    - Highlight peak spending categories.
    - Find periodic behaviours (weekly, monthly, seasonal).
    - List unusual or one-off large transactions.
    - Detect lifestyle patterns (e.g. frequent airtime, utilities, transfers).
    - Show changes over time, e.g. increasing or decreasing spend.

    Return ONLY a JSON object that strictly conforms to the following schema. Do NOT include any markdown code blocks or extra text.

    {{
      "customer_id": "{customer_id}",
      "patterns_detected": [
          {{
            "pattern_type": "recurring_payments",
            "details": "...",
            "evidence": ["transaction examples..."]
          }},
          {{
            "pattern_type": "spending_distribution",
            "details": "...",
            "evidence": ["transaction examples..."]
          }},
          {{
            "pattern_type": "inflow_vs_outflow",
            "details": "...",
            "evidence": ["transaction examples..."]
          }}
      ]
    }}

    Transactions:
    {json.dumps(transactions_sample, indent=2)}
    """
    
    # Instantiate the model and agent within the function for reliability
    groq_model = GroqModel(groq_model_name)
    main_agent = Agent(
        model=groq_model,
        instructions="You are a helpful assistant that processes information and returns structured JSON output. Adhere strictly to the requested schema. Do NOT include any markdown code blocks or extra text."
    )
    
    summary_result = asyncio.run(main_agent.run(prompt, output_type=TransactionSummary))
    
    # Return the parsed data
    return summary_result.output.model_dump(), customer_data

