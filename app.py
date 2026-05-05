from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import sqlite3
import datetime
import os

app = Flask(__name__)
CORS(app)

# Load model once at startup
model = joblib.load("model.pkl")

DB_PATH = "fatigue_logs.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            avg_ms    REAL,
            std_ms    REAL,
            pause_ratio REAL,
            prediction  INTEGER,
            confidence  REAL
        )
    """)
    conn.commit()
    conn.close()

init_db()


def extract_features(intervals):
    """
    intervals: list of millisecond gaps between keystrokes
    Returns: [avg_interval, std_interval, pause_ratio]
    """
    if len(intervals) < 5:
        return None
    arr = np.array(intervals, dtype=float)
    avg   = float(np.mean(arr))
    std   = float(np.std(arr))
    # Pause = keystroke gap > 1 second (1000 ms)
    pause_ratio = float(np.mean(arr > 1000))
    return [avg, std, pause_ratio]


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    intervals = data.get("data", [])

    features = extract_features(intervals)
    if features is None:
        return jsonify({"error": "Need at least 5 keystrokes"}), 400

    X = np.array([features])
    pred  = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][pred])

    label = "Fatigued" if pred == 1 else "Alert"

    # Log to DB
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO predictions VALUES (NULL,?,?,?,?,?,?)",
        (datetime.datetime.now().isoformat(), *features, pred, proba)
    )
    conn.commit()
    conn.close()

    return jsonify({
        "prediction": label,
        "confidence": round(proba * 100, 1),
        "features": {
            "avg_interval_ms": round(features[0], 1),
            "std_interval_ms":  round(features[1], 1),
            "pause_ratio":      round(features[2], 3)
        }
    })


@app.route("/history", methods=["GET"])
def history():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT timestamp, avg_ms, std_ms, pause_ratio, prediction, confidence "
        "FROM predictions ORDER BY id DESC LIMIT 50"
    ).fetchall()
    conn.close()
    return jsonify([
        {
            "timestamp": r[0],
            "avg_ms":    round(r[1], 1),
            "std_ms":    round(r[2], 1),
            "pause_ratio": round(r[3], 3),
            "prediction": "Fatigued" if r[4] == 1 else "Alert",
            "confidence": round(r[5] * 100, 1)
        }
        for r in rows
    ])


if __name__ == "__main__":
    app.run(debug=True, port=5000)
