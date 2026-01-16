import pandas as pd
import numpy as np
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

DATA_DIR = "solution/data"
MODEL_DIR = "solution/model"


# Базовая очистка текста от мусора
def clean_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r"[\"\'\s]+", " ", str(text))
    return text.strip().lower()


# Основная функция препроцессинга. Объединяет таблицы и создаёт финальный набор признаков
def preprocess_data(df_trans, df_term, df_receipts):
    print('Начало препроцессинга...')

    df_term["clean_desc"] = df_term["terminal_description"].apply(clean_text)
    df_receipts["clean_item"] = df_receipts["item_name"].apply(clean_text)

    receipts_agg = (
        df_receipts.groupby("transaction_id")
        .agg(
            {
                "clean_item": lambda x: " ".join(filter(None, x)),
                "item_price": "mean",
                "item_position": "count",
            }
        )
        .reset_index()
    )

    receipts_agg.rename(
        columns={
            "clean_item": "items_text",
            "item_price": "avg_price",
            "item_position": "items_count",
        },
        inplace=True,
    )
    data = df_trans.merge(
        df_term[["terminal_id", "clean_desc"]], on="terminal_id", how="left"
    )
    data = data.merge(receipts_agg, on="transaction_id", how="left")

    data["clean_desc"] = data["clean_desc"].fillna("unknown")
    data["items_text"] = data["items_text"].fillna("no_items")
    data["avg_price"] = data["avg_price"].fillna(0)
    data["items_count"] = data["items_count"].fillna(0)
    data["amount"] = data["amount"].fillna(0)

    data["full_text"] = data["clean_desc"] + " " + data["items_text"]

    # Нужные колонки для обучения. Всё остальное мусор
    essential_columns = ["true_mcc", "full_text", "amount", "avg_price", "items_count"]

    final_data = data[essential_columns].copy()

    print(f'Препроцессинг завершён. Размер данных: {final_data.shape}')
    return final_data

def train_model():
    try:
        df_trans = pd.read_csv(DATA_DIR + "/transactions.csv")
        df_term = pd.read_csv(DATA_DIR + "/terminals.csv")
        df_receipts = pd.read_csv(DATA_DIR + "/receipts.csv")
    except FileNotFoundError as e:
        print(f'Ошибка: Не найдены файлы: {e}')
        return

    # Препроцессинг данных
    data = preprocess_data(df_trans, df_term, df_receipts)

    # Векторизация текста
    print('Векторизация текста...')
    vectorizer = TfidfVectorizer(max_features=1500, stop_words='english')
    text_features = vectorizer.fit_transform(data['full_text']).toarray()

    # Масштабирование числовых признаков
    print('Масштабирование числовых признаков...')
    scaler = StandardScaler()
    num_features = data[['amount', 'avg_price', 'items_count']].values
    num_features_scaled = scaler.fit_transform(num_features)

    # Объединение признаков
    x = np.hstack((text_features, num_features_scaled))
    y = data['true_mcc']

    # Обучение
    print('Обучение модели (Random Forest)...)')
    model = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42)
    model.fit(x, y)

    # Сохранение
    joblib.dump(model, MODEL_DIR + '/model.pkl')
    joblib.dump(vectorizer, MODEL_DIR + '/vectorizer.pkl')
    joblib.dump(scaler, MODEL_DIR + '/scaler.pkl')
    print(f'Модель успешно сохранена в {MODEL_DIR}')

if __name__ == "__main__":
    train_model()
