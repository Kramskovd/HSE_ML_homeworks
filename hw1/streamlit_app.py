import pickle
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="ML Домашнее задание №1", layout="wide")
TRAIN_DATA_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'
MODEL_PATH = Path("model.pickle")
UNIT_COLS = ["mileage", "engine", "max_power"]
NUMS_COLS = ["year", "km_driven", "mileage", "engine", "max_power"]
CATEGORY_COLS = ["seats", "fuel", "seller_type", "transmission", "owner"]
FEATURES = NUMS_COLS + CATEGORY_COLS


@st.cache_resource
def load_train_data():
    return pd.read_csv(TRAIN_DATA_URL)


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        return obj["pipeline"]
    return obj


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean"""
    df = df.copy()
    for c in UNIT_COLS:
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.extract(r"(\d+\.?\d*)")[0].astype(float)
    if "seats" in df.columns:
        df["seats"] = df["seats"].fillna(5).astype(int)
    return df


def get_medians(df):
    return df[NUMS_COLS].median()


def eda(st, df):
    st.caption(f"Всего в обучающей выборке {len(df)} объектов")
    st.caption(f"Дубликатов: {df.duplicated().sum()}")

    st.plotly_chart(
        px.histogram(df, x="selling_price", nbins=60, log_x=False, title="Распределение цены"),
        width="stretch"
    )

    num = st.selectbox("Распределение числового признака", NUMS_COLS, key="eda_num")
    st.plotly_chart(
        px.histogram(df, x=num, nbins=60, title=f"Распределение: {num}"),
        width="stretch"
    )

    column1, column2 = st.columns(2)
    with column1:
        sx = st.selectbox("Связь между ценой и признаком", NUMS_COLS, key="eda_sc")
        sample = df.sample(min(3000, len(df)), random_state=0)
        st.plotly_chart(
            px.scatter(sample, x=sx, y="selling_price", opacity=0.4, title=f"Цена и {sx}"),
            width="stretch"
        )
    with column2:
        cat = st.selectbox("Boxplot цена от признака", CATEGORY_COLS, key="eda_cat")
        st.plotly_chart(
            px.box(df, x=cat, y="selling_price", log_y=True, title=f"Цена по признаку {cat}"),
            width="stretch"
        )

def prediction(st, df):
    mode = st.radio("Способ ввода", ["Ввести вручную", "Загрузить CSV"], horizontal=True)
    
    if mode == "Ввести вручную":
        medians = get_medians(df)
        cols = st.columns(3)
        year = cols[0].number_input("Год выпуска", 1980, 2026, int(medians["year"]))
        km = cols[1].number_input("Пробег, км", 0, 3_000_000, int(medians["km_driven"]), step=1000)
        mileage = cols[2].number_input("Расход (mileage), kmpl", 0.0, 50.0, float(medians["mileage"]))
        
        cols = st.columns(3)
        engine = cols[0].number_input("Объём двигателя, CC", 500, 6000, int(medians["engine"]))
        power = cols[1].number_input("Мощность, bhp", 30.0, 600.0, float(medians["max_power"]))
        seat_opts = sorted(df["seats"].unique().tolist())
        seats = cols[2].selectbox("Число мест", seat_opts, index=seat_opts.index(5) if 5 in seat_opts else 0)
        
        cols = st.columns(4)
        fuel = cols[0].selectbox("Топливо", sorted(df["fuel"].unique()))
        seller = cols[1].selectbox("Продавец", sorted(df["seller_type"].unique()))
        trans = cols[2].selectbox("Коробка передач", sorted(df["transmission"].unique()))
        owner = cols[3].selectbox("Владелец", sorted(df["owner"].unique()))

        if st.button("Предсказать", type="primary"):
            row = pd.DataFrame([{
                "year": year, "km_driven": km, "mileage": mileage, "engine": engine,
                "max_power": power, "seats": seats, "fuel": fuel,
                "seller_type": seller, "transmission": trans, "owner": owner,
            }])[FEATURES]

            price = float(model.predict(row)[0])
            st.metric("Оценка: ", f"{price:,.0f}".replace(",", " "))
    else:
        st.write("Нужные столбцы: " + ", ".join(f"`{c}`" for c in FEATURES))
        file = st.file_uploader("CSV-файл с признаками", type="csv")
        if file is not None:
            df = clean_df(pd.read_csv(file))
            missing = [c for c in FEATURES if c not in df.columns]
            if missing:
                st.error("В файле нет столбцов: " + ", ".join(missing))
            else:
                out = df.copy()
                out["predicted_price"] = model.predict(df[FEATURES]).round(0)
                st.dataframe(out, width="stretch")

def weights(st):
    names = [n.split("__", 1)[-1] for n in model[:-1].get_feature_names_out()]
    weights = pd.DataFrame({"feature": names, "weight": model[-1].coef_.ravel()})
    weights["abs"] = weights["weight"].abs()
    weights["sign"] = weights["weight"].apply(lambda v: "положительный" if v > 0 else "отрицательный")

    st.plotly_chart(
        px.bar(
            weights, 
            x="weight", y="feature", orientation="h", color="sign",
            color_discrete_map={"положительный": "#e26900", "отрицательный": "#2adbf6"},
            title="Коэффициенты модели",
        ),
        width="stretch",
    )

data_train_cleaned = clean_df(load_train_data())
model = load_model()
tab_eda, tab_pred, tab_w = st.tabs(["EDA", "Предсказание", "Веса модели"])

with tab_eda:
   eda(st, data_train_cleaned)

with tab_pred:
    prediction(st, data_train_cleaned)

with tab_w:
    weights(st)
