import pandas as pd
import numpy as np
import joblib
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
MODEL_DIR = "model"


# Базовая очистка текста от мусора
def clean_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r"[\"\'\s]+", " ", str(text))
    return text.strip().lower()


# Основная функция препроцессинга. Объединяет таблицы и создаёт финальный набор признаков
def preprocess_data(df_trans, df_term, df_receipts):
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

    return final_data
