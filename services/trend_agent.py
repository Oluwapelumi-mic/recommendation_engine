# services/trend_agent.py
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from dateutil import parser

class TrendAgent:
    def __init__(self, min_occurrences: int = 3, min_ratio: float = 0.6):
        """
        min_occurrences: minimum number of occurrences of a merchant to consider pattern
        min_ratio: fraction on a preferred day to mark a weekly pattern (e.g. 0.6 => 60% of merchant txs on that day)
        """
        self.min_occurrences = min_occurrences
        self.min_ratio = min_ratio

    @staticmethod
    def _flatten_transactions(transactions: List[Dict]) -> pd.DataFrame:
        # Expect nested structure: { "transaction": { ... }, "beneficiary": {...} }
        rows = []
        for t in transactions:
            tx = t.get("transaction", {})
            try:
                date = tx.get("date") or tx.get("timestamp")
                dt = parser.parse(date) if date else None
            except Exception:
                dt = None

            coords = tx.get("coordinates") or {}
            rows.append({
                "transaction_id": tx.get("transaction_id"),
                "account_number": tx.get("account_number"),
                "merchant": (tx.get("merchant") or "").strip(),
                "category": tx.get("category"),
                "amount": tx.get("amount"),
                "date": dt,
                "latitude": coords.get("latitude"),
                "longitude": coords.get("longitude"),
                "poi_type": tx.get("poi_type") or tx.get("poi_category")
            })
        df = pd.DataFrame(rows)
        return df

    def analyze_user_transactions(self, transactions: List[Dict], account_number: Optional[str] = None) -> Dict:
        """
        Returns patterns keyed by merchant (and poi_type) for the given account_number.
        If account_number is None, uses all transactions.
        """
        df = self._flatten_transactions(transactions)
        # remove missing dates
        df = df.dropna(subset=["date"]).copy()
        if df.empty:
            return {"patterns": [], "summary": "no transactions with parseable dates"}

        df["day_of_week"] = df["date"].dt.day_name()
        df["day_of_month"] = df["date"].dt.day
        df["date_only"] = df["date"].dt.date

        if account_number:
            df = df[df["account_number"] == account_number]
            if df.empty:
                return {"patterns": [], "summary": f"no transactions for account {account_number}"}

        patterns = []
        # group by merchant (or poi_type fallback)
        group_key = "merchant"
        grouped = df.groupby(group_key)

        for merchant, g in grouped:
            total = len(g)
            if total < self.min_occurrences:
                continue

            # day-of-week frequency
            dow_counts = g["day_of_week"].value_counts().to_dict()
            top_day = max(dow_counts, key=dow_counts.get)
            top_count = dow_counts[top_day]
            top_ratio = top_count / total

            # day of month freq (for monthly detection)
            dom_counts = g["day_of_month"].value_counts().to_dict()
            top_dom = max(dom_counts, key=dom_counts.get)
            top_dom_ratio = dom_counts[top_dom] / total

            # compute median days between transactions for this merchant
            dates_sorted = g.sort_values("date")["date"]
            diffs = dates_sorted.diff().dt.days.dropna()
            median_days = float(diffs.median()) if not diffs.empty else None

            # last transaction date
            last_tx = g["date"].max()

            # classify recurrence
            recurrence = None
            recurrence_details = {}
            if top_ratio >= self.min_ratio and top_count >= self.min_occurrences:
                recurrence = "weekly"
                recurrence_details["day_of_week"] = top_day
                recurrence_details["top_day_ratio"] = round(top_ratio, 3)
            elif median_days and 20 <= median_days <= 40:  # rough monthly window
                recurrence = "monthly"
                recurrence_details["day_of_month"] = int(top_dom)
                recurrence_details["top_day_of_month_ratio"] = round(top_dom_ratio, 3)

            # day probabilities for this merchant
            day_prob = {d: int(c)/total for d, c in dow_counts.items()}

            patterns.append({
                "merchant": merchant,
                "poi_type": g["poi_type"].mode().iloc[0] if not g["poi_type"].isna().all() else None,
                "total_tx": int(total),
                "last_tx_date": last_tx.isoformat() if last_tx is not pd.NaT else None,
                "median_days_between": median_days,
                "recurrence": recurrence,
                "recurrence_details": recurrence_details,
                "day_of_week_counts": dow_counts,
                "day_of_week_prob": day_prob,
                "avg_amount": float(g["amount"].mean() if not g["amount"].isnull().all() else 0.0)
            })

        summary = {
            "num_merchants_with_patterns": len(patterns),
            "total_transactions_considered": int(len(df))
        }
        return {"patterns": patterns, "summary": summary}

    def predict_p_tx_for_merchant_on_day(self, patterns: List[Dict], merchant: str, day_of_week: str) -> float:
        """
        Given patterns (from analyze_user_transactions), return estimated probability for given merchant on day_of_week.
        """
        merchant = merchant or ""
        for p in patterns:
            if p["merchant"] == merchant:
                return p.get("day_of_week_prob", {}).get(day_of_week, 0.0)
        return 0.0
