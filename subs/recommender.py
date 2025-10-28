import re
import json
import pandas as pd
import logging
import os
import asyncio
from typing import Optional, List
from pydantic import BaseModel, ValidationError
from pydantic_ai.models.groq import GroqModel
from pydantic_ai import Agent
from prompts import CUSTOMER_SMART_PROMPT, RM_SMART_PROMPT

# -----------------------------------------------------------
# Setup
# -----------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"

# -----------------------------------------------------------
# Load the transaction data once at startup
# -----------------------------------------------------------
try:
    TRANSACTIONS_DF = pd.read_csv("flattened_transactions.csv")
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
def infer_action(merchant: str) -> str:
    merchant_lower = str(merchant).lower()
    if "mtn" in merchant_lower or "airtel" in merchant_lower:
        return "airtime_purchase"
    elif "dstv" in merchant_lower or "gotv" in merchant_lower:
        return "bill_payment"
    elif "transfer" in merchant_lower:
        return "instant_transfer"
    elif "glo" in merchant_lower or "data" in merchant_lower:
        return "internet_purchase"
    elif "food" in merchant_lower or "buka" in merchant_lower:
        return "food_purchase"
    else:
        return "other"

def extract_patterns(transactions: pd.DataFrame):
    """Compress raw transactions into concise, structured behavioural patterns."""
    if not isinstance(transactions, pd.DataFrame):
        raise TypeError("Expected DataFrame input")

    if "merchant" not in transactions.columns:
        logger.warning("No 'merchant' column found; skipping pattern extraction")
        return []

    patterns = []
    grouped = transactions.groupby("merchant", dropna=True)
    for merchant, group in grouped:
        avg_amount = group["amount"].mean()

        # Parse transaction frequency
        if "date" in group.columns and len(group) > 1:
            try:
                group["date"] = pd.to_datetime(group["date"], errors="coerce")
                freq_days = group["date"].diff().dt.days.mode().dropna().iloc[0] if group["date"].notna().sum() > 1 else 30
            except Exception:
                freq_days = 30
        else:
            freq_days = 30

        if freq_days <= 7:
            frequency = "weekly"
        elif freq_days <= 31:
            frequency = "monthly"
        else:
            frequency = "irregular"

        patterns.append({
            "merchant": merchant,
            "action": infer_action(merchant),
            "avg_amount": round(avg_amount, 2),
            "frequency": frequency
        })
    return patterns

# -----------------------------------------------------------
# LLM Recommendation Generation
# -----------------------------------------------------------
async def llm_generate_recommendations(transactions: pd.DataFrame, rec_type="customer", location=None):
    """Run the LLM on compressed transaction patterns."""
    try:
        patterns = extract_patterns(transactions)
        if not patterns:
            return {"error": "No valid transaction patterns found"}

        # STEP 1: Limit the number of merchants to avoid exceeding token limits
        MAX_PATTERNS = 40  # Adjust as needed (Groq prefers under ~20k chars)
        if len(patterns) > MAX_PATTERNS:
            logger.warning(f"Trimming patterns from {len(patterns)} to {MAX_PATTERNS} entries.")
            patterns = sorted(patterns, key=lambda x: x.get("avg_amount", 0), reverse=True)[:MAX_PATTERNS]

        # STEP 2: Dump to JSON safely
        patterns_json = json.dumps(patterns, ensure_ascii=False)

        # STEP 3: Build prompt safely
        base_prompt = CUSTOMER_SMART_PROMPT if rec_type == "customer" else RM_SMART_PROMPT
        full_prompt = f"""
        {base_prompt}

        Below are summarised transaction patterns for this customer.
        Each pattern includes merchant, action type, average amount, and frequency.
        ONLY use what is in this JSON to generate practical, realistic recommendations.
        Do not invent merchants or new actions.

        Transaction Patterns (max {MAX_PATTERNS} entries):
        {patterns_json}

        Location Context: {location or 'unknown'}
        """

        # STEP 4: Log prompt size for debugging
        logger.info(f"Prompt length: {len(full_prompt)} characters")

        # STEP 5: LLM setup
        model = GroqModel(GROQ_MODEL_NAME)
        agent = Agent(
            model=model,
            instructions=(
                "Return valid JSON strictly following the Recommendation schema. "
                "For each recommendation, include a 'confidence' value between 0 and 1 "
                "representing how strongly the action is supported by the transaction pattern. "
                "Do not return a single global confidence value."
                "Do not wrap the result in a list or include extra keys like confidence or poi at the top level."
            )

        )

        # STEP 6: Run model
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
    """Main orchestrator — compresses patterns, calls LLM."""
    try:
        if isinstance(transactions, list):
            transactions = pd.DataFrame(transactions)
        elif not isinstance(transactions, pd.DataFrame):
            return {"error": "Invalid transaction format"}

        if transactions.empty:
            return {"error": "Empty transaction dataset"}

        # Run async LLM recommender
        recommendations = asyncio.run(
            llm_generate_recommendations(transactions, rec_type=rec_type, location=location)
        )

        # Clean weird wrappers like <function=...>{...}</function>
        if isinstance(recommendations, str):
            clean = re.sub(r"<function.*?>|</function>", "", recommendations).strip()
            return json.loads(clean)

        return recommendations

    except Exception as e:
        logger.error(f"Error generating recommendations: {e}")
        return {"error": str(e)}
