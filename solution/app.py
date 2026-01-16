from flask import Flask, request, jsonify
import joblib
import numpy as np
import re
import os

app = Flask(__name__)

model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")
scaler = joblib.load("model/scaler.pkl")


# Такая же очистка как и в train.py
def clean_text(text):
    if not text:
        return ""
    text = re.sub(r"[\"\'\s]+", " ", str(text))
    return text.strip().lower()


# Превращение JSON транзакции в вектор признаков
def prepare_features(data):
    t_desc = clean_text(data.get("terminal_description", ""))

    items = data.get("items", [])
    if not items:
        items_text = "no_items"
        avg_price = 0.0
        items_count = 0
    else:
        # Собираем имена товаров
        item_names = [clean_text(i.get("name", "") for i in items)]
        items_text = " ".join(filter(None, item_names))
        if not items_text:
            items_text = "no_items"

        # Считываем статистику
        prices = [float(i.get("price", 0)) for i in items]
        avg_price = np.mean(prices) if prices else 0.0
        items_count = len(items)

    amount = float(data.get("amount", 0))

    full_text = f"{t_desc} {items_text}"

    # Векторизация
    text_features = vectorizer.fit_transform([full_text]).toarray()

    # Масштабирование чисел (amount, avg_price, items_count)
    num_features = np.array([[amount, avg_price, items_count]])
    num_features_scaled = scaler.transform(num_features)

    return np.hstack((text_features, num_features_scaled))


@app.route("/health", methods=["GET"])
def health():
    if model is None:
        return jsonify({"status": "error", "message": "Model not loaded"}), 503
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if not model:
        return jsonify({"error": "Model not ready"}), 503
    try:
        data = request.get_json()
        features = prepare_features(data)

        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = float(np.max(probabilities))

        return jsonify(
            {
                "transaction_id": data.get("transaction_id", ""),
                "predicted_mcc": int(prediction),
                "confidence": round(confidence, 3),
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    if not model:
        return jsonify({"error": "Model not ready"}), 503
    try:
        data = request.get_json()
        transactions = data.get("transactions", [])
        results = []

        for tx in transactions:
            features = prepare_features(tx)
            prediction = model.predict(features)
            confidence = float(np.max(model.predict_proba(features)[0]))

            results.append(
                {
                    "transaction_id": tx.get("transaction_id"),
                    "predicted_mcc": int(prediction),
                    "confidence": round(confidence, 3),
                }
            )

        return jsonify({"predictions": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/model/info", methods=["GET"])
def model_info():
    return jsonify({"model_name": "mcc-classifier", "model_version": "1.0.0"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
