"""Azure ML online endpoint scoring script (init/run contract).

Request:  {"data": [{"cvss_score": 9.8, "epss_score": 0.84, ...}, ...]}
Response: {"predictions": [{"exploit_probability": 0.71, "priority": "HIGH"}, ...],
           "model_version": "..."}
"""
import json
import logging
import os

import joblib
import pandas as pd

model = None
features = None


def init():
    global model, features
    model_dir = os.getenv("AZUREML_MODEL_DIR", "outputs")
    path = next(os.path.join(r, f) for r, _, fs in os.walk(model_dir)
                for f in fs if f == "model.joblib")
    bundle = joblib.load(path)
    model, features = bundle["model"], bundle["features"]
    logging.info("model loaded with %d features", len(features))


def _priority(p: float) -> str:
    return "HIGH" if p >= 0.5 else "MEDIUM" if p >= 0.2 else "LOW"


def run(raw_data):
    try:
        payload = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
        df = pd.DataFrame(payload["data"])
        missing = [f for f in features if f not in df.columns]
        if missing:
            return {"error": f"missing features: {missing}"}
        probs = model.predict_proba(df[features].astype(float))[:, 1]
        # log inputs+outputs so Azure Monitor / App Insights can track drift
        logging.info(json.dumps({"n": len(df), "mean_prob": float(probs.mean())}))
        return {"predictions": [{"exploit_probability": round(float(p), 4),
                                 "priority": _priority(p)} for p in probs],
                "model_version": os.getenv("AZUREML_MODEL_DIR", "local")}
    except Exception as exc:  # contract: never crash the container
        logging.exception("scoring failed")
        return {"error": str(exc)}
