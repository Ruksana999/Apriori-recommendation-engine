"""
Flask API for live recommendations.
------------------------------------
Wraps the trained Apriori rules behind a REST endpoint so a frontend
or another service can request 'what should we recommend next?' given
a shopping cart.
"""

from flask import Flask, request, jsonify
from apriori_engine import RecommendationEngine

app = Flask(__name__)

# Train once at startup; in production this would be retrained periodically
# as a scheduled job, not on every request.
engine = RecommendationEngine("data/transactions.csv", min_support=0.05, min_confidence=0.3)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/recommend", methods=["POST"])
def recommend():
    """
    Request body: {"cart": ["bread", "milk"]}
    Response: {"cart": [...], "recommendations": [{"item": "eggs", "lift": 2.1}, ...]}
    """
    data = request.get_json(silent=True) or {}
    cart = data.get("cart")

    if not cart or not isinstance(cart, list):
        return jsonify({"error": "Request body must include a non-empty 'cart' list"}), 400

    recommendations = engine.recommend(cart, top_n=5)
    return jsonify({"cart": cart, "recommendations": recommendations})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
