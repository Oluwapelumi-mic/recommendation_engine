# app.py
from flask import Flask, request, jsonify, send_from_directory
import logging
import pandas as pd
import os
from engines.transaction_engine import TransactionEngine
from engines.location_engine import LocationEngine
from services.recommender import generate_smart_recommendations
from next_best_action_engine import generate_next_best_actions


app = Flask(__name__, static_folder=".", static_url_path="")
logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"

# Pre-generate top recommendations at app startup
print("Generating initial next-best actions for dashboard...")
try:
    # You can adjust CSV path and number of actions (3–5)
    TOP_RECOMMENDATIONS = generate_next_best_actions(
        transactions="expanded_transactions.csv",
        top_n=5,
        use_llm=False  # Set to True if you want Groq model refinement
    )
    print(f"Generated {len(TOP_RECOMMENDATIONS)} top actions successfully.")
except Exception as e:
    print("⚠️ Error generating next-best actions at startup:", e)
    TOP_RECOMMENDATIONS = []




# Load the transaction data once at startup
try:
    TRANSACTIONS_DF = pd.read_csv("expanded_transactions.csv")
except Exception as e:
    logger.exception("Failed to load transaction data")
    TRANSACTIONS_DF = pd.DataFrame()


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(".", "index.html")

@app.route("/get_recommendations", methods=["POST"])
def get_recommendations():
    data = request.get_json() or {}
    customer_id = data.get("customer_id", "").strip()
    rec_type = data.get("rec_type", "").strip()
    current_location = data.get("current_location") or data.get("location") or None

    if not customer_id:
        return jsonify({"error": "Please provide a customer ID"}), 400

    if rec_type not in ["customer", "rm"]:
        return jsonify({"error": "rec_type must be 'customer' or 'rm'"}), 400

    if TRANSACTIONS_DF.empty:
        return jsonify({"error": "No transaction data loaded"}), 500

    try:
        # Filter transactions for the specific customer
        customer_df = TRANSACTIONS_DF[TRANSACTIONS_DF["customer_id"] == customer_id]

        if customer_df.empty:
            return jsonify({"error": f"No transactions found for Customer ID {customer_id}"}), 404

        # Pass the entire customer transaction JSON directly to the LLM recommender
        transactions_json = customer_df.to_dict(orient="records")

        recommendations = generate_smart_recommendations(
            transactions_json,  # pass JSON directly, not dataframe
            rec_type,
            location=current_location
        )

        # Optionally, enrich recommendations with location data
        # enriched = LocationEngine().enrich_with_location(recommendations, current_location)

        # Directly return the enriched recommendations (DecisionModel removed)
        return jsonify(recommendations), 200

    except Exception as e:
        logger.exception("Unexpected error in /get_recommendations")
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500
    
@app.route("/top_recommendations", methods=["GET"])
def top_recommendations():
    return jsonify({"top_recommendations": TOP_RECOMMENDATIONS})



@app.route("/test", methods=["GET"])
def test():
    return jsonify({
        "status": "Mega AI Banking system running ✅",
        "transactions_loaded": not TRANSACTIONS_DF.empty,
        "total_transactions": len(TRANSACTIONS_DF)
        
    })

if __name__ == "__main__":
    logger.info("Starting Mega AI Banking Assistant....")
    print("Loaded columns:", TRANSACTIONS_DF.columns.tolist())
    app.run(debug=True, host="0.0.0.0", port=5000)
