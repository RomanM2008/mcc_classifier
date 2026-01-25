from flask import Flask, request, jsonify
import pandas as pd
import joblib
import numpy as np
import re
import traceback

MAX_TRANSACTIONS = 100
app = Flask(__name__)

try:
    model = joblib.load("model/model.pkl")
    preprocessor = joblib.load("model/preprocessor.pkl")
    mcc_mapping = joblib.load("model/mcc_mapping.pkl")
    print("Модель полностью загружена")
except FileNotFoundError as e:
    print(f"Ошибка: Не найдены файлы: {e}")


def clean_text(text):
    trash_words = {"common", "thing"}
    if pd.isna(text) or text is None:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]+", " ", text).strip()
    filtered_words = [word for word in text.split() if word not in trash_words]
    clean_texts = " ".join(filtered_words)
    return clean_texts

# Превращение JSON транзакции в вектор признаков
def prepare_features(data):
    terminal_name = data.get("terminal_name", "")
    terminal_description = data.get("terminal_description")
    city = data.get("city", "unknown")
    amount = float(data.get("amount", 0))

    items = data.get("items", [])

    if not items:
        items_text = ""
        avg_price = 0.0
        max_price = 0.0
        min_price = 0.0
        price_std = 0.0
        items_count = 0
    else:
        item_names = [clean_text(i.get("name", "")) for i in items]
        items_text = " ".join(filter(None, item_names))
        prices = [float(i.get("price", 0)) for i in items]
        if prices:
            avg_price = np.mean(prices)
            max_price = np.max(prices)
            min_price = np.min(prices)
            price_std = np.std(prices)
            items_count = len(prices)
        else:
            avg_price = max_price = min_price = price_std = 0.0
            items_count = 0

    price_range = max_price - min_price
    price_ratio = max_price / (avg_price + 1e-5)
    terminal_description = clean_text(terminal_description)
    full_text = f"{terminal_name} {terminal_description} {items_text}".strip()

    df_features = pd.DataFrame([{
        "full_text": full_text,
        "terminal_city": city,
        "amount": amount,
        "avg_price": avg_price,
        "max_price": max_price,
        "price_std": price_std,
        "min_price": min_price,
        "price_ratio": price_ratio,
        "price_range": price_range,
        "items_count": items_count}])

    return df_features


@app.route("/health", methods=["GET"])
def health():
    if model is None:
        return jsonify({"status": "error", "message": "Model not loaded"}), 503
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    if not model:
        return jsonify({"error": "Model not ready"}), 503
    try:
        data = request.get_json()
        features_df = prepare_features(data)
        features_transformed = preprocessor.transform(features_df)

        prediction = model.predict(features_transformed)[0]
        probabilities = model.predict_proba(features_transformed)[0]
        confidence = float(np.max(probabilities))

        predicted_mcc = mcc_mapping.get(prediction, int(prediction))

        return jsonify({"transaction_id": data.get("transaction_id", ""),
                        "predicted_mcc": int(predicted_mcc),
                        "confidence": round(confidence, 3)}), 200
    except Exception as e:
        print("ОШИБКА:", e)
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 400


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    if not model:
        return jsonify({"error": "Model not ready"}), 503
    try:
        data = request.get_json()
        transactions = data.get("transactions", [])
        if not transactions:
            return jsonify({"predictions": []}), 200
        if len(transactions) > MAX_TRANSACTIONS:
            return jsonify({"error": f"Too many transactions! Max: {MAX_TRANSACTIONS}"}), 400
        df_list = [prepare_features(tx) for tx in transactions]
        full_df = pd.concat(df_list, ignore_index=True)
        features_transformed = preprocessor.transform(full_df)
        predictions = model.predict(features_transformed)
        probabilities = model.predict_proba(features_transformed)
        confidences = np.max(probabilities, axis=1)

        results = []
        for i, tx in enumerate(transactions):
            prediction_idx = predictions[i]
            predicted_mcc = mcc_mapping.get(prediction_idx, int(prediction_idx))

            results.append({
                "transaction_id": tx.get("transaction_id", ""),
                "predicted_mcc": int(predicted_mcc),
                "confidence": round(float(confidences[i]), 3)
                })
        return jsonify({"predictions": results}), 200
    except Exception as e:
        print("ОШИБКА:", e)
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 400


@app.route("/model/info", methods=["GET"])
def model_info():
    return jsonify({"model_name": "mcc-classifier", "model_version": "1.0.0"}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
