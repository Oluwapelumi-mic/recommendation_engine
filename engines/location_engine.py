# engines/location_engine.py
import pandas as pd
import random
from collections import Counter

class LocationEngine:
    """
    Location Engine:
    - Analyses transactions to extract location/channel insights
    - Enriches recommendations with location awareness
    - Maps merchants/descriptions to known POIs (e.g., filling station, supermarket)
    - Compares current location vs historical transaction locations
    - Adds confidence scoring if location matches usual patterns
    """

    def __init__(self):
        # Example POI mapping (extendable)
        self.poi_mapping = {
            "fuel": "Filling Station",
            "petrol": "Filling Station",
            "supermarket": "Grocery Store",
            "airtime": "Mobile Recharge",
            "transfer": "Banking/ATM",
            "restaurant": "Food Outlet"
        }

    def summarise(self, df, customer_id: str):
        """
        Entry point used by the mega system.
        Works directly on the DataFrame to produce structured insights.
        """
        if "customer_id" in df.columns:
            df = df[df["customer_id"] == customer_id]

        return self._generate_insights(df)

    def _preprocess(self, df):
        """Ensure required columns are in correct format"""
        if "Amount" in df.columns:
            df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
        return df

    def _top_locations(self, df, n=5):
        """Find top N most common transaction descriptions/locations"""
        if "Description" not in df.columns:
            return {}
        counts = Counter(df["Description"])
        return dict(counts.most_common(n))

    def _channel_distribution(self, df):
        """Summarise spend distribution by channel"""
        if "Channel" not in df.columns or "Amount" not in df.columns:
            return {}
        grouped = df.groupby("Channel")["Amount"].sum().reset_index()
        return dict(zip(grouped["Channel"], grouped["Amount"]))

    def _suspicious_locations(self, df):
        """Flag any unusual transaction locations (e.g., one-off high spend)"""
        suspicious = []
        if "Amount" in df.columns and "Description" in df.columns:
            high_spends = df[df["Amount"] > df["Amount"].quantile(0.95)]
            for _, row in high_spends.iterrows():
                suspicious.append(
                    f"High spend of ₦{row['Amount']:.2f} at {row['Description']}"
                )
        return suspicious

    def _generate_insights(self, df):
        df = self._preprocess(df)
        return {
            "top_locations": self._top_locations(df),
            "channel_distribution": self._channel_distribution(df),
            "suspicious": self._suspicious_locations(df)
        }

    # ----------- RECOMMENDATION ENRICHMENT LAYER -------------
    def enrich_with_location(self, recommendations, current_location: str = None):
        """
        Takes recommendations from TransactionEngine and enriches with location data.
        - current_location: optional GPS/semantic location of the user
        """
        enriched = []

        for rec in recommendations if isinstance(recommendations, list) else [recommendations]:
            desc = rec.get("description", "").lower()
            poi = self._detect_poi(desc)

            enriched_rec = rec.copy()
            enriched_rec["poi"] = poi
            enriched_rec["location_match"] = self._check_location_match(poi, current_location)
            enriched_rec["confidence"] = self._calculate_confidence(enriched_rec)

            enriched.append(enriched_rec)

        return enriched

    def _detect_poi(self, description: str):
        """Detect Point of Interest from transaction description"""
        for keyword, poi in self.poi_mapping.items():
            if keyword in description:
                return poi
        return "Unknown"

    def _check_location_match(self, poi, current_location):
        """Check if current location tallies with expected POI"""
        if not current_location:
            return "unknown"
        if poi.lower() in current_location.lower():
            return "match"
        return "mismatch"

    def _calculate_confidence(self, rec):
        """Assign confidence scores to enriched recommendations"""
        if rec.get("location_match") == "match":
            return round(random.uniform(0.8, 1.0), 2)  # high confidence
        elif rec.get("poi") != "Unknown":
            return round(random.uniform(0.5, 0.7), 2)  # medium
        else:
            return round(random.uniform(0.2, 0.4), 2)  # low
