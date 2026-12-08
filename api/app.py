import os
import sys
import json
import time
import hashlib
from datetime import datetime, timezone
import joblib
import pandas as pd
import redis
from pymongo import MongoClient
from flask import Flask, request, jsonify

sys.path.append("/app/ml")
from features import engineer_features, generate_retention_recommendations, NUMERIC_COLS, CATEGORICAL_COLS

app = Flask(__name__)

MODEL_PATH = "/app/models/churn_model.joblib"
STATS_PATH = "/app/models/stats_summary.json"

model = joblib.load(MODEL_PATH)
with open(STATS_PATH, "r", encoding="utf-8") as f:
    stats_summary = json.load(f)

redis_client = redis.Redis(host=os.getenv("REDIS_HOST", "redis"), port=6379, decode_responses=True)
mongo_client = MongoClient(os.getenv("MONGO_URI", "mongodb://mongo:27017/"))
db = mongo_client["churn_db"]
logs_collection = db["predictions"]

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": stats_summary.get("best_model_name"),
        "redis": redis_client.ping(),
        "mongo": True
    })

@app.route("/stats/summary", methods=["GET"])
def get_stats():
    return jsonify(stats_summary)

@app.route("/predict/churn", methods=["POST"])
def predict_churn():
    start_time = time.time()
    payload = request.get_json()
    if not payload:
        return jsonify({"error": "Порожній JSON-запит"}), 400

    cache_key = "churn:" + hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    cached_res = redis_client.get(cache_key)
    
    if cached_res:
        result = json.loads(cached_res)
        result["cached"] = True
        result["latency_ms"] = round((time.time() - start_time) * 1000, 2)
        return jsonify(result)

    df_input = pd.DataFrame([payload])
    df_feat = engineer_features(df_input)
    X_input = df_feat[NUMERIC_COLS + CATEGORICAL_COLS]

    churn_prob = float(model.predict_proba(X_input)[0, 1])
    retention_plan = generate_retention_recommendations(payload, churn_prob)

    result = {
        "churn_probability_pct": round(churn_prob * 100, 2),
        "risk_level": retention_plan["risk_level"],
        "recommendations": retention_plan["recommendations"],
        "estimated_churn_reduction_pct": retention_plan["estimated_churn_reduction_pct"],
        "model_used": stats_summary.get("best_model_name"),
        "cached": False,
        "latency_ms": round((time.time() - start_time) * 1000, 2)
    }

    redis_client.setex(cache_key, 3600, json.dumps(result, ensure_ascii=False))

    log_entry = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "contract": payload.get("Contract"),
        "tenure": payload.get("tenure"),
        "monthly_charges": payload.get("MonthlyCharges"),
        "churn_probability_pct": result["churn_probability_pct"],
        "risk_level": result["risk_level"]
    }
    logs_collection.insert_one(log_entry)

    return jsonify(result)

@app.route("/monitoring/recent", methods=["GET"])
def monitoring_recent():
    records = list(logs_collection.find({}, {"_id": 0}).sort("timestamp", -1).limit(15))
    return jsonify({"records": records})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)