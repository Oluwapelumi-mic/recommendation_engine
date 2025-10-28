from sentence_transformers import SentenceTransformer, util
import torch
import re
import json
import pandas as pd
import numpy as np
import logging
import os
import asyncio
from typing import Optional, List
from pydantic import BaseModel, ValidationError
from collections import Counter
from datetime import datetime
from pydantic_ai.models.groq import GroqModel
from pydantic_ai import Agent
from prompts import CUSTOMER_SMART_PROMPT, RM_SMART_PROMPT

# -----------------------------------------------------------
# Setup

def infer_time_of_day(dt: datetime) -> str:
    """Classify a timestamp into morning, afternoon, evening, or late night."""
    if pd.isna(dt):
        return "unknown"
    hour = dt.hour
    if 5 <= hour < 12:
        return "morning"
    elif 12 <= hour < 17:
        return "afternoon"
    elif 17 <= hour < 24:
        return "evening"


# -----------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"

# ----------------------------------------------------------
# Load the transaction data once at startup
# -----------------------------------------------------------
try:
    TRANSACTIONS_DF = pd.read_csv("expanded_transactions.csv")
except Exception as e:
    logger.exception("Failed to load transaction data")
    TRANSACTIONS_DF = pd.DataFrame()

# -----------------------------------------------------------
# Schema Definitions
# -----------------------------------------------------------
class Beneficiary(BaseModel):
    recipientName: Optional[str] = None
    recipientBank: Optional[str] = None
    recipientBankCode: Optional[int] = None

class Recommendation(BaseModel):
    action: str
    description: str
    amount: float
    merchant: Optional[str] = None
    frequency: Optional[str] = None
    confidence: Optional[float] = None  # Add confidence here
    beneficiary: Optional[Beneficiary] = None
    time_of_day: Optional[str] = None

class CustomerRecommendationsOutput(BaseModel):
    recommendations: List[Recommendation]


# -----------------------------------------------------------
# Clean Groq Wrappers
# -----------------------------------------------------------
def clean_groq_response(text: str) -> str:
    """Remove Groq's weird wrappers like <function=...>{...}</function>."""
    cleaned = re.sub(r"<function.*?>", "", text)
    cleaned = re.sub(r"</function>", "", cleaned)
    return cleaned.strip()

# -----------------------------------------------------------
# Core LLM Recommendation Engine
# -----------------------------------------------------------

# Load the embedding model once (very lightweight)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# 1. Predefined service categories (from your PRODUCT_SERVICES)
SERVICE_LABELS = {
    "airtime_or_data_purchase": ["mtn", "airtel", "glo", "9mobile", "data", "recharge", "bundle"],
    "bill_payment": ["dstv", "gotv", "nepa", "electric", "ikeja electric", "water bill", "land use charge", "tax"],
    "internet_services": ["wifi", "spectranet", "swift", "fibre", "broadband"],
    "transport_expense": ["uber", "bolt", "danfo", "brt", "okada", "fuel", "nnpc", "mobil", "total", "rainoil", "conoil"],
    "food_purchase": ["restaurant", "food", "buka", "chicken republic", "sweet sensation", "canteen", "eatery"],
    "shopping_expense": ["supermarket", "shoprite", "store", "vendor", "market", "jumia", "konga"],
    "entertainment_expense": ["cinema", "concert", "filmhouse", "showmax", "spotify", "apple music", "netflix"],
    "medical_expense": ["hospital", "clinic", "pharmacy", "health", "chemist"],
    "education_payment": ["school", "college", "university", "tuition", "exam", "lesson"],
    "auto_repair": ["mechanic", "autofix", "tyre", "car wash", "battery", "spare parts"],
    "fitness_expense": ["gym", "fitzone", "fitness", "yoga"],
    "donation_or_tithe": ["church", "mosque", "donation", "charity", "ngo", "offering"],
    "rent_payment": ["landlord", "rent", "estate", "agent", "housing"],
    "loan_repayment": ["loan", "credit", "repay", "debt"],
    "savings": ["save", "target savings", "auto save", "piggyvest", "cowrywise"]
}

# Precompute embeddings for service categories
SERVICE_EMBEDDINGS = {
    category: embedding_model.encode(" ".join(keywords), convert_to_tensor=True)
    for category, keywords in SERVICE_LABELS.items()
}


def infer_action_dynamic(merchant: str, description: str = "") -> str:
    """
    Hybrid approach:
    1. Rule-based matching (fast and reliable for known merchants)
    2. Semantic similarity fallback (for unseen or fuzzy merchants)
    """
    merchant_text = str(merchant or "").lower().strip()
    desc_text = str(description or "").lower().strip()
    combined_text = f"{merchant_text} {desc_text}"

    # 1️⃣ Rule-based quick match
    for category, keywords in SERVICE_LABELS.items():
        if any(k in combined_text for k in keywords):
            return category

    # 2️⃣ Semantic similarity fallback
    try:
        query_embedding = embedding_model.encode(combined_text, convert_to_tensor=True)
        similarities = {
            category: float(util.cos_sim(query_embedding, emb))
            for category, emb in SERVICE_EMBEDDINGS.items()
        }
        best_match = max(similarities, key=similarities.get)
        if similarities[best_match] > 0.45:  # confidence threshold
            return best_match
        else:
            return "other"
    except Exception as e:
        print(f"[Warning] Semantic inference failed: {e}")
        return "other"



def extract_patterns(transactions: pd.DataFrame):
    """
    Extract structured behavioural patterns from a transaction DataFrame,
    including time/day awareness and frequency detection.
    """
    if not isinstance(transactions, pd.DataFrame):
        raise TypeError("Expected DataFrame input")

    if transactions.empty:
        logger.warning("No transaction data found; returning empty pattern list.")
        return []

    # Ensure necessary columns exist
    required_cols = {"merchant", "amount", "date"}
    missing = required_cols - set(transactions.columns)
    if missing:
        logger.warning(f"Missing columns {missing}; pattern extraction may be incomplete.")

    # Clean & prepare data
    df = transactions.copy()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["merchant", "date"])
    df["day_of_week"] = df["date"].dt.day_name()
    df["hour"] = df["date"].dt.hour

    # Helper: time of day bucket
    df["time_of_day"] = df["date"].apply(infer_time_of_day)


    patterns = []

    # Group transactions by merchant for behaviour summarisation
    grouped = df.groupby("merchant", dropna=True)
    for merchant, group in grouped:
        if group.empty:
            continue

        avg_amount = round(group["amount"].mean(), 2)
        std_amount = round(group["amount"].std(ddof=0), 2) if len(group) > 1 else 0.0
        count = len(group)
        first_seen = group["date"].min().strftime("%Y-%m-%d")
        last_seen = group["date"].max().strftime("%Y-%m-%d")

        # Frequency estimation (days between transactions)
        freq_days = 30  # default
        try:
            sorted_dates = group["date"].sort_values().dropna().unique()
            if len(sorted_dates) > 1:
                diffs = np.diff(sorted_dates).astype("timedelta64[D]").astype(int)
                median_gap = np.median(diffs)
                freq_days = int(median_gap)
        except Exception:
            logger.exception("Failed to compute frequency days for merchant %s", merchant)

        if freq_days <= 7:
            frequency = "weekly"
        elif freq_days <= 31:
            frequency = "monthly"
        else:
            frequency = "irregular"

        # Temporal histograms (normalised)
        dow_hist = group["day_of_week"].value_counts(normalize=True).to_dict()
        tod_hist = group["time_of_day"].value_counts(normalize=True).to_dict()

        # Recentness score baseline (used later for confidence)
        days_since_last = (datetime.utcnow().date() - group["date"].max().date()).days
        recency = max(0, 1 - days_since_last / 90)  # decays over ~3 months

        # Build the pattern object
        patterns.append({
            "merchant": merchant,
            "avg_amount": avg_amount,
            "std_amount": std_amount,
            "count": count,
            "frequency": frequency,
            "first_seen": first_seen,
            "last_seen": last_seen,
            "dow_hist": dow_hist,
            "tod_hist": tod_hist,
            "recency_score": round(recency, 3),
            "action": infer_action_dynamic(merchant, description=group["description"].iloc[0] if "description" in group.columns else "")

        })

    logger.info(f"Extracted {len(patterns)} behavioural patterns from transactions.")
    return patterns

# -----------------------------------------------------------
# LLM Recommendation Generation
# -----------------------------------------------------------
async def llm_generate_recommendations(transactions: pd.DataFrame, rec_type="customer", location=None):
    """
    Generate AI-driven financial recommendations based on extracted behavioural and time-aware transaction patterns.
    """
    try:
        # STEP 1: Extract behavioural and temporal patterns
        patterns = extract_patterns(transactions)
        if not patterns:
            return {"error": "No valid transaction patterns found"}

        # STEP 2: Limit to avoid exceeding token limits (Groq prefers under ~20k chars)
        MAX_PATTERNS = 40
        if len(patterns) > MAX_PATTERNS:
            logger.warning(f"Trimming patterns from {len(patterns)} to {MAX_PATTERNS} entries.")
            patterns = sorted(patterns, key=lambda x: x.get("avg_amount", 0), reverse=True)[:MAX_PATTERNS]

        # STEP 3: Prepare JSON data for the LLM
        patterns_json = json.dumps(patterns, ensure_ascii=False, indent=2)
        logger.info(f"Extracted {len(patterns)} time-aware behavioural patterns.")

        # STEP 4: Build descriptive summary for clarity
        summary = (
            f"Customer exhibits {len(patterns)} unique merchant interactions. "
            f"Patterns include spending frequency, average transaction amount, "
            f"and time-based features such as peak transaction hours and active days."
        )

        # STEP 5: Base prompt selection (Customer or RM mode)
        base_prompt = CUSTOMER_SMART_PROMPT if rec_type == "customer" else RM_SMART_PROMPT

        # STEP 6: Compose full context prompt
        full_prompt = f"""
        {base_prompt}

        {summary}

        Each transaction pattern includes:
        - Merchant name and category
        - Action type inferred from the merchant
        - Average transaction amount
        - Transaction frequency (weekly, monthly, irregular)
        - Temporal behaviour (peak_hour, active_days)
        - Spending trends over time

        Use these attributes to generate realistic, personalised, and time-aware recommendations.
        For example, if the customer frequently transacts at night or weekends, adjust suggestions accordingly.
        Avoid inventing merchants or actions not present in the data.

        Transaction Patterns (max {MAX_PATTERNS} entries):
        {patterns_json}

        Location Context: {location or 'unknown'}
        """

        # STEP 7: Log prompt stats
        logger.info(f"Prompt length: {len(full_prompt)} characters")

        # STEP 8: Configure model and output structure
        model = GroqModel(GROQ_MODEL_NAME)
        agent = Agent(
            model=model,
            instructions=(
                "Return valid JSON strictly following the Recommendation schema. "
                "For each recommendation, include a 'confidence' value between 0 and 1 "
                "representing how strongly the action is supported by the transaction pattern. "
                "Do not return a single global confidence value. "
                "Do not wrap the result in a list or include extra keys like confidence or poi at the top level."
            )
        )

        # STEP 9: Run model and validate output
        result = await agent.run(full_prompt, output_type=CustomerRecommendationsOutput)
        return result.output.model_dump()

    except ValidationError as e:
        logger.error(f"Pydantic validation failed: {e}")
        return {"error": "Validation failed", "details": str(e)}

    except Exception as e:
        if "400" in str(e):
            logger.error("400 Bad Request — possibly due to malformed or oversized prompt.")
        elif "429" in str(e):
            logger.error("429 Too Many Requests — Groq rate limit hit.")
        logger.error(f"LLM generation failed: {e}")
        return {"error": str(e)}


# -----------------------------------------------------------
# Main Entry Function
# -----------------------------------------------------------
def generate_smart_recommendations(transactions: pd.DataFrame, rec_type="customer", location=None):
    """
    Main orchestrator — validates data, triggers async LLM recommendation engine,
    and ensures the output is always a clean, usable JSON response.
    """
    try:
        # STEP 1: Normalise input type
        if isinstance(transactions, list):
            transactions = pd.DataFrame(transactions)
        elif not isinstance(transactions, pd.DataFrame):
            logger.error("Invalid transaction format — expected DataFrame or list of records.")
            return {"error": "Invalid transaction format"}

        # STEP 2: Validate data
        if transactions.empty:
            logger.warning("Received empty transaction dataset.")
            return {"error": "Empty transaction dataset"}

        # STEP 3: Run async LLM recommender safely
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # For environments that already have an active event loop (e.g. FastAPI, notebooks)
                recommendations = asyncio.ensure_future(
                    llm_generate_recommendations(transactions, rec_type=rec_type, location=location)
                )
                recommendations = loop.run_until_complete(recommendations)
            else:
                recommendations = loop.run_until_complete(
                    llm_generate_recommendations(transactions, rec_type=rec_type, location=location)
                )
        except RuntimeError:
            # If no loop exists, create one manually
            recommendations = asyncio.run(
                llm_generate_recommendations(transactions, rec_type=rec_type, location=location)
            )

        # STEP 4: Clean and validate LLM output
        if isinstance(recommendations, str):
            clean = re.sub(r"<function.*?>|</function>", "", recommendations).strip()
            try:
                return json.loads(clean)
            except json.JSONDecodeError:
                logger.error("Failed to decode LLM response as JSON.")
                return {"error": "Invalid JSON format returned from LLM"}

        # STEP 5: Return already parsed dict output
        return recommendations

    except Exception as e:
        logger.exception(f"Error generating recommendations: {e}")
        return {"error": str(e)}
# -----------------------------------------------------------