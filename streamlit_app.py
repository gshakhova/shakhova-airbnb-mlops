"""Локальный интерфейс анализа результатов инференса модели цены Airbnb.

Запуск из корня репозитория:

    streamlit run streamlit_app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import ks_2samp

DEFAULT_BASELINE = Path("predictions/baseline_val.csv")
DEFAULT_NEW = Path("predictions/new_test.csv")
NO_TARGET = "(нет истинных меток)"

st.set_page_config(page_title="Airbnb: анализ предсказаний", layout="wide")
st.title("Анализ результатов инференса - цена Airbnb")
st.caption("Offline-анализ CSV с предсказаниями.")

# читаем и загружаем данные

@st.cache_data

def read_csv(source) -> pd.DataFrame:

    return pd.read_csv(source)

def load_sample(label, uploaded, default_path):

    """Чтение файла."""

    if uploaded is not None:

        source, name = uploaded, uploaded.name

    elif default_path.exists():

        source, name = default_path, str(default_path)

    else:

        return None, None

    try:

        df = read_csv(source)

    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        
        st.error(f"{label}: не удалось прочитать CSV ({error})")
        st.stop()

    if df.empty:

        st.error(f"{label}: в файле нет строк")
        st.stop()

    return df, name

st.sidebar.header("Данные")

uploaded_new = st.sidebar.file_uploader("Новая выборка (CSV)", type=["csv"])
uploaded_base = st.sidebar.file_uploader("Базовая выборка (CSV)", type=["csv"])

new_df, new_name = load_sample("Новая выборка", uploaded_new, DEFAULT_NEW)
base_df, base_name = load_sample("Базовая выборка", uploaded_base, DEFAULT_BASELINE)

if new_df is None:

    st.info("Загрузите CSV с предсказаниями в боковой панели "
            "или подготовьте файлы командой `python make_predictions.py`.")
    st.stop()

st.sidebar.caption(f"Новая: `{new_name}`")
st.sidebar.caption(f"Базовая: `{base_name}`" if base_df is not None else "Базовая: не загружена")

# переходим к выбору столбцов

numeric_cols = new_df.select_dtypes("number").columns.tolist()

if not numeric_cols:

    st.error("В CSV нет числовых столбцов с предсказаниями.")
    st.stop()

st.sidebar.header("Столбцы")

pred_col = st.sidebar.selectbox("Предсказание", numeric_cols,
                                index=numeric_cols.index("prediction") if "prediction" in numeric_cols else 0)

target_options = [NO_TARGET] + [c for c in numeric_cols if c != pred_col]

target_col = st.sidebar.selectbox("Истинное значение (необязательно)", 
                                  target_options,
                                  index=target_options.index("price") if "price" in target_options else 0)

target_col = None if target_col == NO_TARGET else target_col

if base_df is not None and pred_col not in base_df.columns:

    st.error(f"В базовой выборке нет столбца `{pred_col}`.")
    st.stop()

segment_options = [c for c in ["room_type", "property_type", "neighbourhood_cleansed"] if c in new_df.columns]

# Фильтруем по сегменту

st.sidebar.header("Фильтр")

if "room_type" in new_df.columns:

    room_types = sorted(new_df["room_type"].dropna().unique().tolist())
    selected_rooms = st.sidebar.multiselect("Тип жилья (room_type)", room_types, default=room_types)

    new_df = new_df[new_df["room_type"].isin(selected_rooms)]

    if base_df is not None and "room_type" in base_df.columns:

        base_df = base_df[base_df["room_type"].isin(selected_rooms)]

    if new_df.empty:

        st.warning("Выберите хотя бы один тип жилья.")
        st.stop()

upper_pct = st.sidebar.slider("Перцентиль", 90, 100, 99,
                              help="Цены имеют длинный хвост - значения выше границы попадают в последний столбец.")

def summary(values: pd.Series) -> dict:

    """Основные статистики распределения предсказаний."""

    return {"объектов": int(values.size),
            "пропусков": int(values.isna().sum()),
            "среднее": values.mean(),
            "std": values.std(),
            "min": values.min(),
            "p10": values.quantile(0.10),
            "p25": values.quantile(0.25),
            "медиана": values.median(),
            "p75": values.quantile(0.75),
            "p90": values.quantile(0.90),
            "p99": values.quantile(0.99),
            "max": values.max()}

def histogram_shares(samples: dict, upper: float, n_bins: int = 30) -> pd.DataFrame:

    """Доли объектов по одинаковым интервалам для нескольких выборок."""

    edges = np.linspace(0, upper, n_bins + 1)
    width = edges[1] - edges[0]
    result = {}

    for name, values in samples.items():

        clipped = values.dropna().clip(upper=upper - width / 2)
        counts, _ = np.histogram(clipped, bins=edges)
        result[name] = counts / max(counts.sum(), 1)

    return pd.DataFrame(result, index=edges[:-1].round(0).astype(int))

def quality(df: pd.DataFrame) -> dict:

    """Метрики регрессии, если в CSV есть истинные значения."""

    data = df[[target_col, pred_col]].dropna()
    y, p = data[target_col], data[pred_col]
    errors = p - y
    non_zero = y != 0
    return {"Всего объектов с меткой": len(data),
            "MAE": errors.abs().mean(),
            "RMSE": float(np.sqrt((errors ** 2).mean())),
            "MdAE": errors.abs().median(),
            "MdAPE": float((errors[non_zero].abs() / y[non_zero]).median()),
            "R2": float(1 - (errors ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "Смещение": errors.mean()}

new_pred = new_df[pred_col]
samples = {"Новая": new_pred}

if base_df is not None:

    samples = {"Базовая": base_df[pred_col], "Новая": new_pred}

upper = float(pd.concat(samples.values()).quantile(upper_pct / 100))

tab_new, tab_compare, tab_data = st.tabs(["Новая выборка", "Сравнение с базовой", "Данные"])

# Новая выборка

with tab_new:

    stats = summary(new_pred)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Объектов", f"{stats['объектов']:,}".replace(",", " "))
    c2.metric("Средний прогноз", f"{stats['среднее']:.1f} фунтов")
    c3.metric("Медиана", f"{stats['медиана']:.1f} фунтов")
    c4.metric("Std", f"{stats['std']:.1f} фунтов")
    c5.metric("Пропуски в прогнозе", stats["пропусков"])

    left, right = st.columns(2)

    with left:

        st.subheader("Распределение предсказаний")
        st.caption(f"Доля объектов по интервалам цены, фунты. Последний столбец: ≥ p{upper_pct}.")
        st.bar_chart(histogram_shares({"Новая": new_pred}, upper),
                     x_label="Прогноз цены, фунты", y_label="Доля объектов")
    
    with right:

        if segment_options:

            segment = st.selectbox("Сегмент", segment_options, key="segment_new")
            st.subheader(f"Средний прогноз по {segment}")
            by_segment = (new_df.groupby(segment)[pred_col].agg(["mean", "size"])
                                .sort_values("size", ascending=False).head(15))
            st.bar_chart(by_segment["mean"], 
                         x_label=segment, 
                         y_label="Средний прогноз, фунты",
                         horizontal=True)

    st.subheader("Статистики предсказаний")
    st.dataframe(pd.DataFrame([stats], index=["Новая"]).round(2))

    if target_col is not None:

        st.subheader("Качество (есть истинные значения)")
        q = quality(new_df)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"{q['MAE']:.1f} фунтов")
        m2.metric("RMSE", f"{q['RMSE']:.1f} фунтов")
        m3.metric("MdAPE", f"{q['MdAPE']:.1%}")
        m4.metric("R2", f"{q['R2']:.3f}")

        st.caption("Истинная цена и прогноз")
        visible = new_df[(new_df[target_col] <= upper) & (new_df[pred_col] <= upper)]
        st.scatter_chart(visible, x=target_col, y=pred_col,
                         color="room_type" if "room_type" in visible.columns else None)

    if {"latitude", "longitude"}.issubset(new_df.columns):
        
        with st.expander("Объекты на карте"):

            st.map(new_df.dropna(subset=["latitude", "longitude"]).head(5000),
                   latitude="latitude", longitude="longitude", size=20)

# Сравнение базовой и новой выборок

with tab_compare:

    if base_df is None:

        st.info("Загрузите базовую выборку в боковой панели, чтобы сравнить распределения.")
    
    else:

        base_pred = base_df[pred_col]
        base_stats, new_stats = summary(base_pred), summary(new_pred)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Объектов (новая)", new_stats["объектов"],
                  f"{new_stats['объектов'] - base_stats['объектов']:+d}")
        c2.metric("Средний прогноз", f"{new_stats['среднее']:.1f} фунтов",
                  f"{new_stats['среднее'] - base_stats['среднее']:+.1f}", delta_color="off")
        c3.metric("Медиана", f"{new_stats['медиана']:.1f} фунтов",
                  f"{new_stats['медиана'] - base_stats['медиана']:+.1f}", delta_color="off")
        c4.metric("p90", f"{new_stats['p90']:.1f} фунтов",
                  f"{new_stats['p90'] - base_stats['p90']:+.1f}", delta_color="off")

        left, right = st.columns(2)

        with left:

            st.subheader("Гистограммы в долях")
            st.caption("Одинаковые интервалы для обеих выборок, доли вместо количеств.")
            st.bar_chart(histogram_shares(samples, upper), stack=False,
                         x_label="Прогноз цены, фунты", y_label="Доля объектов")

        with right:

            st.subheader("Квантили предсказаний")
            st.caption("Если линии совпадают, распределения похожи.")
            levels = np.arange(1, 100)
            quantiles = pd.DataFrame({name: values.quantile(levels / 100).to_numpy()
                                     for name, values in samples.items()}, index=levels)
            st.line_chart(quantiles, x_label="Перцентиль", y_label="Прогноз цены, фунты")

        st.subheader("Статистики: базовая, новая и разница")
        table = pd.DataFrame([base_stats, new_stats], index=["Базовая", "Новая"])
        table.loc["Разница"] = table.loc["Новая"] - table.loc["Базовая"]
        st.dataframe(table.round(2))

        st.subheader("Тест на сдвиг распределения")
        ks = ks_2samp(base_pred.dropna(), new_pred.dropna())
        t1, t2 = st.columns(2)
        t1.metric("KS-статистика", f"{ks.statistic:.3f}")
        t2.metric("KS p-value", f"{ks.pvalue:.3g}")
        st.caption("KS-статистика - максимальная разница между функциями распределения (0 - совпадают).")

        common_segments = [c for c in segment_options if c in base_df.columns]

        if common_segments:

            segment = st.selectbox("Сегмент", common_segments, key="segment_compare")
            st.subheader(f"Средний прогноз по {segment}")
            top = new_df[segment].value_counts().head(10).index
            by_segment = pd.DataFrame({"Базовая": base_df[base_df[segment].isin(top)].groupby(segment)[pred_col].mean(),
                                       "Новая": new_df[new_df[segment].isin(top)].groupby(segment)[pred_col].mean()})

            st.bar_chart(by_segment, 
                         stack=False, 
                         horizontal=True,
                         x_label=segment, 
                         y_label="Средний прогноз, фунты")

        if target_col is not None and target_col in base_df.columns:

            st.subheader("Качество на базовой и новой выборках")
            st.dataframe(pd.DataFrame([quality(base_df), quality(new_df)],
                                      index=["Базовая", "Новая"]).round(3))
        else:

            st.caption("Истинных меток нет, метрики качества не считаются.")

# таблица

with tab_data:

    st.subheader("Предсказания новой выборки")
    show_cols = [c for c in ["listing_id", "snapshot_date", "neighbourhood_cleansed",
                             "room_type", "accommodates", "bedrooms", target_col, pred_col]
                 if c is not None and c in new_df.columns]
    
    view = new_df[show_cols] if len(show_cols) > 1 else new_df
    
    if target_col is not None:

        view = view.assign(abs_error=(new_df[pred_col] - new_df[target_col]).abs())
        view = view.sort_values("abs_error", ascending=False)
        st.caption("Отсортировано по абсолютной ошибке.")
    
    st.dataframe(view, hide_index=True)
    st.download_button("Скачать CSV", view.to_csv(index=False).encode("utf-8"),
                       file_name="predictions_filtered.csv", mime="text/csv")
