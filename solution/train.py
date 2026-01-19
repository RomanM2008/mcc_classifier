import pandas as pd
import numpy as np
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from nltk.stem.snowball import SnowballStemmer

DATA_DIR = "data"
MODEL_DIR = "model"

stemmer = SnowballStemmer("english")

# Базовая очистка текста от мусора
def clean_text(text):
    """
    [('common', 132), ('stuff', 129), ('basic', 115), ('thing', 107),
    ('regular', 102), ('service', 89), ('piece', 89), ('unit', 80), ('order', 64), ('general', 60)]
    """
    trash_words = {"common", "thing"}
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]+", " ", text).strip()
    filtered_words = [word for word in text.split() if word not in trash_words]
    clean_texts = " ".join(filtered_words)
    return clean_texts

# Основная функция препроцессинга. Объединяет таблицы и создаёт финальный набор признаков
def preprocess_data(df_trans, df_term, df_receipts):
    print('Начало препроцессинга...')

    receipts_agg = (df_receipts.groupby("transaction_id").agg({
                "item_name": lambda x: " ".join(filter(clean_text, x)),
                "item_price": ["mean", "max", "std", "min", "count"],
            }).reset_index())
    receipts_agg.columns = ["transaction_id", "items_text", "avg_price", "max_price", "price_std", "min_price", "items_count"]

    receipts_agg["price_range"]  =receipts_agg["max_price"] - receipts_agg["min_price"]

    data = df_trans.merge(df_term, on="terminal_id", how="left")
    data = data.merge(receipts_agg, on="transaction_id", how="left")

    data["full_text"] = (data["terminal_name"].fillna("") + " " +
                         data["terminal_description"].apply(clean_text).fillna("") + " " +
                         data["items_text"].apply(clean_text).fillna(""))

    data["price_ratio"] = data["max_price"] / (data["avg_price"] + 1e-5)

    cols_to_fix = ["price_std", "avg_price", "max_price", "min_price", "price_range", "price_ratio", "items_count"]
    data[cols_to_fix] = data[cols_to_fix].fillna(0)
    data["terminal_city"] = data["terminal_city"].fillna("unknown")
    data = data.drop_duplicates()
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

    log_pipe = Pipeline([
        ('log', FunctionTransformer(np.log1p)),
        ('std', StandardScaler()),
    ])

    text_features = FeatureUnion([
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=2500)),
        ('word', TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=1500)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('text', text_features, 'full_text'),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['terminal_city']),
        ('num_log', log_pipe, ['amount']),
        ('num_std', StandardScaler(), ['avg_price', 'max_price', 'price_std', 'min_price', 'price_ratio', 'price_range', 'items_count']),
    ])

    x = preprocessor.fit_transform(data)

    unique_mcc = sorted(data["true_mcc"].unique())
    mcc_to_id = {mcc: i for i, mcc in enumerate(unique_mcc)}
    id_to_mcc = {i: mcc for mcc, i in mcc_to_id.items()}
    y = data["true_mcc"].map(mcc_to_id).values

    # Разделение на Обучение и Тестирование
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.15, random_state=42, stratify=y)

    # Обучение модели
    print(f"Обучение модели XGBoost на {x_train.shape[0]} примерах")
    model = XGBClassifier(n_estimators=1000,
        learning_rate=0.03,
        max_depth=6,
        gamma=0.1,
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
