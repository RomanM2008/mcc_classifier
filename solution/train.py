import pandas as pd
import numpy as np
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier
from nltk.stem.snowball import SnowballStemmer

DATA_DIR = "data"
MODEL_DIR = "model"

stemmer = SnowballStemmer("english")

# Базовая очистка текста от мусора
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]+", " ", text)
    words = text.split()
    clean_words = [stemmer.stem(w) for w in words if len(w) > 2]
    return " ".join(clean_words)

def is_generic_name(name):
    patterns = [r"store\d+", r"shop\d+", r"location\d+", r"place\d+"]
    name = str(name).lower()
    for p in patterns:
        if re.search(p, name): return 1
    return 0

# Основная функция препроцессинга. Объединяет таблицы и создаёт финальный набор признаков
def preprocess_data(df_trans, df_term, df_receipts):
    print('Начало препроцессинга...')

    df_term["clean_desc"] = df_term["terminal_description"].apply(clean_text)
    df_receipts["clean_item"] = df_receipts["item_name"].apply(clean_text)

    receipts_agg = (
        df_receipts.groupby("transaction_id").agg({
                "clean_item": lambda x: " ".join(filter(None, x)),
                "item_price": ["mean", "max", "std", "count"],
            }).reset_index())

    receipts_agg.columns = ["transaction_id", "items_text", "avg_price", "max_price", "price_std", "items_count"]

    data = df_trans.merge(df_term, on="terminal_id", how="left")
    data = data.merge(receipts_agg, on="transaction_id", how="left")

    data["full_text"] = data["clean_desc"] + " " + data["items_text"]
    data["is_generic"] = data["terminal_name"].apply(is_generic_name)

    data["price_std"] = data["price_std"].fillna(0)
    data["avg_price"] = data["avg_price"].fillna(0)
    data["max_price"] = data["max_price"].fillna(0)
    data["items_count"] = data["items_count"].fillna(0)

    data["terminal_city"] = data["terminal_city"].fillna("unknown")

    return data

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

    preprocessor = ColumnTransformer(transformers=[
        ('text', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=3000), 'full_text'),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['terminal_city']),
        ('num', StandardScaler(), ['amount', 'avg_price', 'max_price', 'price_std', 'items_count']),
        ('bin', 'passthrough', ['is_generic'])
    ])

    x = preprocessor.fit_transform(data)

    unique_mcc = sorted(data["true_mcc"].unique())
    mcc_to_id = {mcc: i for i, mcc in enumerate(unique_mcc)}
    id_to_mcc = {i: mcc for mcc, i in mcc_to_id.items()}
    y = data["true_mcc"].map(mcc_to_id).values

    # Разделение на Обучение и Тестирование
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    # Обучение модели
    print(f"Обучение модели XGBoost на {x_train.shape[0]} примерах")
    model = XGBClassifier(n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42)

    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)

    acc = accuracy_score(y_test, y_pred)

    # Считаем уверенность
    max_probs = np.max(y_proba, axis=1)
    correct_mask = (y_test == y_pred)
    conf_correct = np.mean(max_probs[correct_mask])
    conf_error = np.mean(max_probs[~correct_mask]) if np.any(max_probs[~correct_mask]) else 0

    print("\n--- РЕЗУЛЬТАТЫ ---")
    print(f"ТОЧНОСТЬ (Accuracy):      {acc:.2%}")
    print(f"Уверенность (верно):      {conf_correct:.1%}")
    print(f"Уверенность (ошибка):     {conf_error:.1%}")

    # Сохранение
    joblib.dump(model, MODEL_DIR + '/model.pkl')
    joblib.dump(preprocessor, MODEL_DIR + '/preprocessor.pkl')
    joblib.dump(id_to_mcc, MODEL_DIR + '/mcc_mapping.pkl')
    print(f'Модель успешно сохранена в {MODEL_DIR}')

if __name__ == "__main__":
     train_model()
