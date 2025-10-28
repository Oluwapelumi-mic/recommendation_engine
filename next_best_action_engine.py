# next_best_action_engine.py
import os
import json
import math
import asyncio
from datetime import datetime, timedelta
from collections import Counter, defaultdict

import pandas as pd
import numpy as np

# Optional Groq import (LLM refinement). If not available, the script falls back gracefully.
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except Exception:
    GROQ_AVAILABLE = False

# -----------------------
# Configuration
# -----------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_NAME = "openai/gpt-oss-20b"

# -----------------------
# Helpers
# -----------------------
def infer_category_from_text(text: str) -> str:
    """Hybrid inference: try to infer a category from merchant or description text."""
    if not isinstance(text, str) or not text.strip():
        return "other"
    s = text.lower()
    mapping = {
        "telecom": ["mtn", "airtel", "glo", "9mobile", "data", "airtime", "mtn nigeria", "airtel nigeria"],
        "utilities": ["ikeja electric", "nepa", "electric", "eko electric", "water", "bill", "electricity"],
        "food": ["buka", "restaurant", "canteen", "mama", "chicken", "food", "eatery", "cafe"],
        "transport": ["uber", "bolt", "brt", "okada", "taxi", "fuel", "nnpc", "total", "mobil", "bus"],
        "shopping": ["shoprite", "jumia", "market", "store", "supermarket", "mall"],
        "entertainment": ["dstv", "netflix", "showmax", "cinema", "music", "spotify"],
        "health": ["hospital", "clinic", "pharmacy", "chemist"],
        "education": ["school", "tuition", "university", "college", "school fees"],
        "finance": ["loan", "savings", "deposit", "transfer", "bank", "credit"],
        "auto": ["garage", "autofix", "mechanic", "car"],
    }
    for cat, keywords in mapping.items():
        if any(kw in s for kw in keywords):
            return cat
    return "other"

def suggest_best_time_for_category(category: str) -> str:
    mapping = {
        "telecom": "Morning (6am–10am)",
        "utilities": "Evening (6pm–9pm)",
        "food": "Afternoon (12pm–3pm)",
        "transport": "Morning & Evening (commute hours)",
        "shopping": "Weekend",
        "entertainment": "Evening or Weekend",
        "health": "Anytime",
        "education": "Before term start / weekend",
        "finance": "Start of the month",
        "auto": "Weekday morning",
        "other": "Anytime"
    }
    return mapping.get(category, "Anytime")

def craft_base_suggestion(merchant: str, category: str, avg_amount: float, frequency: str) -> str:
    merchant_title = merchant.title() if merchant else "this merchant"
    if category == "telecom":
        return f"Top up data/airtime for {merchant_title} based on historically regular purchases."
    if category == "utilities":
        return f"Set up an automated payment or reminder for {merchant_title} utility bills."
    if category == "food":
        return f"Consider setting a weekly food budget; {merchant_title} appears frequently."
    if category == "transport":
        return f"Consider preloading transport credits or scheduling weekly transfers for transportation."
    if category == "shopping":
        return f"Track or cap your spending at {merchant_title} to manage shopping expenses."
    if category == "entertainment":
        return f"Review subscriptions (e.g. TV/streaming) and consolidate or schedule payment to avoid interruptions."
    if category == "health":
        return f"Allocate a small health buffer for recurring visits/payments to {merchant_title}."
    if category == "education":
        return f"Start a savings plan for upcoming tuition or school fees when payments are recurring."
    if category == "finance":
        return f"Consider automating savings or using a small recurring transfer into a savings bucket."
    if category == "auto":
        return f"Plan for periodic auto repairs for {merchant_title}; consider saving monthly for maintenance."
    return f"Monitor spending at {merchant_title} and consider automations to simplify payments."

# -----------------------
# Pattern extraction + scoring
# -----------------------
def extract_patterns(df: pd.DataFrame) -> list:
    """
    Build condensed merchant-level patterns: avg_amount, count, recency_score, frequency, peak times.
    Expects flattened CSV with at least: 'merchant' and 'date' columns (case-insensitive).
    """
    if df is None:
        return []

    # Normalise column names
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]

    # Find merchant and date columns (flexible)
    merchant_col = next((c for c in df.columns if "merchant" in c), None)
    date_col = next((c for c in df.columns if "date" in c), None)
    amount_col = next((c for c in df.columns if "amount" in c), None)

    if merchant_col is None or date_col is None or amount_col is None:
        # not fatal — return empty patterns
        return []

    df = df[[merchant_col, date_col, amount_col]].dropna(subset=[merchant_col, date_col])
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df["merchant_clean"] = df[merchant_col].astype(str).str.strip()
    df["amount_num"] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0)
    df["day_of_week"] = df[date_col].dt.day_name()
    df["hour"] = df[date_col].dt.hour

    patterns = []
    grouped = df.groupby("merchant_clean", dropna=True)
    now = datetime.utcnow().date()

    # compute global maxs for normalization
    counts = grouped.size().to_dict()
    max_count = max(counts.values()) if counts else 1
    avg_amounts = {m: round(g["amount_num"].mean(), 2) for m, g in grouped}
    max_amount = max(avg_amounts.values()) if avg_amounts else 1

    for merchant, group in grouped:
        count = len(group)
        avg_amount = float(round(group["amount_num"].mean(), 2))
        std_amount = float(round(group["amount_num"].std(ddof=0) if count > 1 else 0.0, 2))

        # recency (days since last)
        days_since_last = (now - group[date_col].max().date()).days
        recency_score = max(0.0, 1.0 - days_since_last / 90.0)  # decays over 90 days

        # frequency estimate (median gap in days)
        freq_days = 30
        try:
            sorted_dates = group[date_col].sort_values().dropna().values
            if len(sorted_dates) > 1:
                diffs = np.diff(sorted_dates).astype("timedelta64[D]").astype(int)
                median_gap = int(np.median(diffs)) if len(diffs) > 0 else 30
                freq_days = median_gap
        except Exception:
            freq_days = 30

        if freq_days <= 7:
            frequency = "weekly"
        elif freq_days <= 31:
            frequency = "monthly"
        else:
            frequency = "irregular"

        # temporal histograms
        dow_hist = group["day_of_week"].value_counts(normalize=True).to_dict()
        hour_hist = group["hour"].value_counts(normalize=True).to_dict()
        peak_hour = int(max(hour_hist.items(), key=lambda x: x[1])[0]) if hour_hist else None

        category = infer_category_from_text(merchant)
        norm_amount = (avg_amount / max_amount) if max_amount > 0 else 0.0
        norm_count = (count / max_count) if max_count > 0 else 0.0

        # scoring: weighted combination (tunable)
        score = 0.45 * recency_score + 0.35 * norm_count + 0.20 * norm_amount
        score = max(0.0, min(1.0, score))  # clamp to [0,1]

        patterns.append({
            "merchant": merchant,
            "avg_amount": avg_amount,
            "std_amount": std_amount,
            "count": int(count),
            "recency_score": round(recency_score, 3),
            "frequency": frequency,
            "first_seen": str(group[date_col].min().date()),
            "last_seen": str(group[date_col].max().date()),
            "dow_hist": dow_hist,
            "hour_hist": hour_hist,
            "peak_hour": peak_hour,
            "category": category,
            "score": round(score, 3)
        })

    # return patterns sorted by score descending
    patterns_sorted = sorted(patterns, key=lambda x: x["score"], reverse=True)
    return patterns_sorted

# -----------------------
# Build next-best actions (rule-based) then optional LLM refine
# -----------------------
def build_next_best_actions_from_patterns(patterns: list, top_n: int = 3) -> list:
    actions = []
    for p in patterns[:top_n]:
        merchant = p.get("merchant")
        category = p.get("category", "other")
        avg_amount = p.get("avg_amount", 0.0)
        frequency = p.get("frequency", "irregular")
        next_action_text = craft_base_suggestion(merchant, category, avg_amount, frequency)
        recommended_time = suggest_best_time_for_category(category)
        actions.append({
            "merchant": merchant,
            "category": category,
            "next_best_action": next_action_text,
            "recommended_time": recommended_time,
            "confidence": round(p.get("score", 0.0), 3)
        })
    return actions

async def refine_actions_with_groq(actions: list) -> list:
    """Optionally call Groq LLM to rewrite text kindly and keep keys intact."""
    if not GROQ_AVAILABLE or not GROQ_API_KEY:
        return actions

    client = Groq(api_key=GROQ_API_KEY)

    prompt = (
        "You are a helpful, concise banking assistant. "
        "You will receive a JSON array of candidate next-best actions. "
        "For each item preserve keys merchant, category, recommended_time, and confidence. "
        "Rewrite the 'next_best_action' text to be clearer, personalised, and actionable in 1-2 sentences. "
        "Respond strictly with the updated JSON array (no extra text).\n\n"
        f"INPUT:\n{json.dumps(actions, indent=2, ensure_ascii=False)}\n\nOUTPUT:"
    )

    try:
        resp = await client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a concise and factual banking assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=800
        )
        # Groq returns; try to parse JSON from reply
        content = resp.choices[0].message.content
        # Remove potential wrappers
        content_clean = content.strip()
        # Attempt to find first JSON object/array in text
        start = content_clean.find("[")
        end = content_clean.rfind("]") + 1
        if start != -1 and end != -1:
            json_text = content_clean[start:end]
            refined = json.loads(json_text)
            # Ensure required keys exist and keep confidence from original if not provided
            for i, item in enumerate(refined):
                if "confidence" not in item:
                    item["confidence"] = actions[i].get("confidence", 0.0)
            return refined
        # fallback
        return actions
    except Exception:
        return actions

# -----------------------
# Public API
# -----------------------
def generate_next_best_actions(transactions, top_n: int = 3, use_llm: bool = False):
    """
    Main entry point.
    `transactions` may be a pandas.DataFrame, list-of-dicts, or path to CSV.
    Returns a list of top N next-best actions (dicts).
    """
    # Load input into DataFrame if necessary
    if isinstance(transactions, str):
        df = pd.read_csv(transactions)
    elif isinstance(transactions, list):
        df = pd.DataFrame(transactions)
    elif isinstance(transactions, pd.DataFrame):
        df = transactions.copy()
    else:
        raise TypeError("transactions must be DataFrame, list, or CSV path")

    patterns = extract_patterns(df)
    if not patterns:
        return []

    base_actions = build_next_best_actions_from_patterns(patterns, top_n=top_n)

    if use_llm and GROQ_AVAILABLE and GROQ_API_KEY:
        # refine with LLM
        refined = asyncio.run(refine_actions_with_groq(base_actions))
    else:
        refined = base_actions

    # Save to file for quick access by frontend if desired
    out_path = "next_best_actions.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(refined, f, indent=2, ensure_ascii=False)

    return refined

# -----------------------
# CLI test
# -----------------------
if __name__ == "__main__":
    CSV = "expanded_transactions.csv"
    use_llm_flag = bool(os.environ.get("USE_NBA_LLM", "").strip())
    print(f"Using LLM refine: {use_llm_flag} (Groq available: {GROQ_AVAILABLE}, GROQ_API_KEY set: {bool(GROQ_API_KEY)})")
    try:
        top_actions = generate_next_best_actions(CSV, top_n=3, use_llm=use_llm_flag)
        print("Top next-best actions:")
        for a in top_actions:
            print(f"- [{a['confidence']:.2f}] {a['category']} — {a['next_best_action']} (best time: {a['recommended_time']})")
    except Exception as exc:
        print("Error running engine:", exc)
