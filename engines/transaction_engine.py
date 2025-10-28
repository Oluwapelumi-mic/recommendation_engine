
# engines/transaction_engine.py
import pandas as pd
from collections import defaultdict
from datetime import datetime
from services.summarizer import smart_summarize_transactions

class TransactionEngine:
    """
    Transaction Engine:
    - Loads and normalises transaction data
    - Detects recurring patterns (weekly, monthly, daily)
    - Highlights anomalies or deviations
    - Combines LLM semantic summary and rule-based statistics
    - Returns (combined_summary_dict, customer_df)
    """

    def summarise(self, df: pd.DataFrame, customer_id: str):
        """
        Entry point used by the mega system.
        Returns a tuple: (combined_summary_dict, customer_df)
        """
        # Defensive copy
        if df is None or df.empty:
            return {"error": "No transactions available"}, pd.DataFrame()

        df = df.copy()

        # Normalise simple column whitespace
        df.columns = [c.strip() for c in df.columns]

        # Find customer ID column
        cust_cols = ["customer_id", "customerid", "account_id", "customer_ref", "account_number"]
        cust_col = next((col for col in cust_cols if col in df.columns), None)
        if not cust_col:
            return {"error": f"Customer ID column not found. Available: {list(df.columns)}"}, pd.DataFrame()

        # Ensure consistent type and filter customer rows
        df[cust_col] = df[cust_col].astype(str)
        customer_df = df[df[cust_col].str.lower() == str(customer_id).lower()].copy()

        if customer_df.empty:
            available_customers = df[cust_col].unique()[:10]
            return {"error": f"Customer '{customer_id}' not found. Available: {list(available_customers)}"}, pd.DataFrame()

        # Step 1: LLM summarisation (run on customer_df to limit context)
        try:
            llm_summary = smart_summarize_transactions(customer_df, customer_id)
        except Exception as e:
            llm_summary = {"error": f"LLM summarisation failed: {str(e)}"}

        # Step 2: Rule-based statistical analysis (run on customer_df)
        rule_based = self._generate_insights(customer_df)

        # Combined structure
        combined = {
            "customer_id": customer_id,
            "llm_summary": llm_summary,
            "rule_based_summary": rule_based
        }

        # Return both the structured summary and the actual customer transactions DataFrame
        return combined, customer_df

    # ------------------------------
    # Internal rule-based analysis
    # ------------------------------
    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and normalise data for analysis"""
        if "Trans. Date" in df.columns:
            df["Trans. Date"] = pd.to_datetime(df["Trans. Date"], errors="coerce")
        elif "date" in [c.lower() for c in df.columns]:
            # attempt common names
            possible = next((c for c in df.columns if "date" in c.lower()), None)
            if possible:
                df[possible] = pd.to_datetime(df[possible], errors="coerce")
                df.rename(columns={possible: "Trans. Date"}, inplace=True)

        if "Amount" in df.columns:
            df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
        elif "amount" in [c.lower() for c in df.columns]:
            possible = next((c for c in df.columns if "amount" in c.lower()), None)
            if possible:
                df[possible] = pd.to_numeric(df[possible], errors="coerce")
                df.rename(columns={possible: "Amount"}, inplace=True)

        # create derived cols if we have a Trans. Date
        if "Trans. Date" in df.columns:
            df["weekday"] = df["Trans. Date"].dt.day_name()
            df["month"] = df["Trans. Date"].dt.month_name()
        return df

    def _recurring_patterns(self, df: pd.DataFrame):
        patterns = defaultdict(list)
        if "Description" in df.columns and "weekday" in df.columns:
            grouped = df.groupby(["Description", "weekday"]).size().reset_index(name="count")
            for _, row in grouped.iterrows():
                if row["count"] > 2:
                    patterns[row["Description"]].append(f"Recurring on {row['weekday']}")
        return dict(patterns)

    def _monthly_trends(self, df: pd.DataFrame):
        trends = {}
        if "month" in df.columns and "Amount" in df.columns:
            monthly = df.groupby("month")["Amount"].sum().reset_index()
            for _, row in monthly.iterrows():
                trends[row["month"]] = {"total_spend": float(row["Amount"])}
        return trends

    def _inflow_vs_outflow(self, df: pd.DataFrame):
        # If your data has explicit credit/debit labels, adapt this
        inflow = outflow = 0.0
        if "type" in df.columns:
            inflow = df[df["type"].str.lower() == "credit"]["Amount"].sum() if "Amount" in df.columns else 0.0
            outflow = df[df["type"].str.lower() == "debit"]["Amount"].sum() if "Amount" in df.columns else 0.0
        elif "Amount" in df.columns:
            # fallback: assume positive = inflow, negative = outflow
            inflow = df[df["Amount"] >= 0]["Amount"].sum()
            outflow = df[df["Amount"] < 0]["Amount"].sum()
        return {"inflow": float(inflow), "outflow": float(outflow)}

    def _anomalies(self, df: pd.DataFrame, patterns: dict):
        anomalies = []
        if "weekday" in df.columns and "Description" in df.columns:
            today = datetime.today().strftime("%A")
            for desc, recs in patterns.items():
                for rec in recs:
                    if today in rec:
                        if not any((df["Description"] == desc) & (df["weekday"] == today)):
                            anomalies.append(f"Expected {desc} on {today}, but not found.")
        return anomalies

    def _generate_insights(self, df: pd.DataFrame):
        df = self._preprocess(df)
        patterns = self._recurring_patterns(df)
        return {
            "patterns": patterns,
            "trends": self._monthly_trends(df),
            "inflow_vs_outflow": self._inflow_vs_outflow(df),
            "anomalies": self._anomalies(df, patterns)
        }

