import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os
import inspect
from typing import Optional, List, Tuple, Any


# Page config
st.set_page_config(page_title="Streamlit EDA + Predict + Weights", layout="wide")
st.title("Интерактивное приложение: EDA • Predict • Weights")


# ---------- helpers ----------
@st.cache_data
def read_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)


@st.cache_resource
def load_joblib(file):
    return joblib.load(file)


def get_feature_names(model: Any,
                      df: Optional[pd.DataFrame],
                      features_from_file: Optional[List[str]]) -> Optional[List[str]]:
    # 1) если пользователь загрузил список фичей — используем его
    if features_from_file and isinstance(features_from_file, (list, tuple)) and len(features_from_file) > 0:
        return list(features_from_file)

    # 2) если модель sklearn 1.0+ и есть feature_names_in_
    if hasattr(model, "feature_names_in_"):
        try:
            return list(model.feature_names_in_)
        except Exception:
            pass

    # 3) иначе пытаемся взять из датафрейма
    if df is not None:
        return list(df.columns)

    return None


def safe_predict(model: Any, X: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    # sanity checks
    if inspect.isclass(model):
        raise ValueError("Загружен класс модели, а не обученный экземпляр. Сохраните обученный estimator/pipeline в model.joblib.")
    if not hasattr(model, "predict") or not callable(getattr(model, "predict")):
        raise ValueError("Объект модели не имеет метода predict. Проверьте, что сохранён обученный estimator/pipeline.")
    # сначала predict_proba если есть (классификация)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        pred = np.argmax(proba, axis=1)
        return pred, proba
    # иначе обычный predict
    pred = model.predict(X)
    return pred, None


def unwrap_estimator_for_weights(model: Any) -> Any:
    """Recursively unwrap nested estimators (Pipelines, searches, wrappers)
    to find an estimator exposing coef_. If none found, return the original.
    """
    visited = set()

    def _dig(obj: Any) -> Any:
        # stop on coef_
        if hasattr(obj, "coef_"):
            return obj

        oid = id(obj)
        if oid in visited:
            return obj
        visited.add(oid)

        # sklearn Pipeline or compatible (search reversed for last estimator)
        if hasattr(obj, "steps") and isinstance(getattr(obj, "steps"), list):
            for _, step in reversed(obj.steps):
                candidate = _dig(step)
                if hasattr(candidate, "coef_"):
                    return candidate

        # GridSearchCV / RandomizedSearchCV
        for attr in ("best_estimator_", "estimator"):
            if hasattr(obj, attr):
                candidate = _dig(getattr(obj, attr))
                if hasattr(candidate, "coef_"):
                    return candidate

        # Common wrappers
        for attr in ("final_estimator", "final_estimator_", "base_estimator", "classifier", "regressor"):
            if hasattr(obj, attr):
                candidate = _dig(getattr(obj, attr))
                if hasattr(candidate, "coef_"):
                    return candidate

        return obj

    return _dig(model)


def unbundle_artifact(obj: Any) -> Tuple[Any, Optional[List[str]]]:
    """Unwrap a bundled artifact like {'model': ..., 'features': [...]} if provided.
    Returns (model, features_list_or_None).
    """
    try:
        if isinstance(obj, dict):
            model = obj.get("model") or obj.get("estimator") or obj.get("pipeline") or obj.get("clf")
            feats = obj.get("features") or obj.get("feature_names")
            if feats is not None and not isinstance(feats, (list, tuple)):
                try:
                    feats = list(feats)
                except Exception:
                    feats = None
            return model if model is not None else obj, list(feats) if feats is not None else None
    except Exception:
        pass
    return obj, None


# ---------- sidebar ----------
st.sidebar.header("Загрузка данных и модели")

# Optional defaults from repo outputs
DEFAULT_DATA_PATH = "data/derived/data.csv"
DEFAULT_MODEL_PATH = "data/derived/model.pkl"
DEFAULT_FEATURES_PATH = "data/derived/features.joblib"
ALT_DATA_PATH = "HW/data/derived/data.csv"
ALT_MODEL_PATH = "HW/data/derived/model.joblib"
ALT_FEATURES_PATH = "HW/data/derived/features.joblib"

data_file = st.sidebar.file_uploader("CSV с признаками (для EDA и/или batch predict)", type=["csv"])
model_file = st.sidebar.file_uploader("Модель sklearn (*.joblib / *.pkl)", type=["joblib", "pkl"])
features_file = st.sidebar.file_uploader("Список признаков (features.joblib) — опционально", type=["joblib", "pkl"])

# Resolve data source: uploaded file or default path
df: Optional[pd.DataFrame] = None
data_source = None
if data_file is not None:
    data_source = data_file
elif os.path.exists(DEFAULT_DATA_PATH):
    data_source = DEFAULT_DATA_PATH
elif os.path.exists(ALT_DATA_PATH):
    data_source = ALT_DATA_PATH
if data_source is not None:
    try:
        df = read_csv(data_source)
        st.sidebar.success(f"CSV загружен: {df.shape[0]} строк, {df.shape[1]} столбцов")
        if data_file is None and isinstance(data_source, str):
            st.sidebar.info(f"Использован файл по умолчанию: {data_source}")
    except Exception as e:
        st.sidebar.error(f"Не удалось прочитать CSV: {e}")

"""
Подготовим контейнер для списка признаков до загрузки модели, чтобы можно было
подхватить его из .pkl/.joblib бандла и использовать дальше в UI.
"""
features_list: Optional[List[str]] = None
features_source = None

model: Optional[Any] = None
model_source = None
if model_file is not None:
    model_source = model_file
elif os.path.exists(DEFAULT_MODEL_PATH):
    model_source = DEFAULT_MODEL_PATH
elif os.path.exists(ALT_MODEL_PATH):
    model_source = ALT_MODEL_PATH
if model_source is not None:
    try:
        loaded = load_joblib(model_source)
        # Support bundled .pkl/.joblib dicts with {'model': ..., 'features': ...}
        model, bundled_features = unbundle_artifact(loaded)
        st.sidebar.success("Модель загружена ✅")
        if model_file is None and isinstance(model_source, str):
            st.sidebar.info(f"Использован файл по умолчанию: {model_source}")
        if features_list is None and bundled_features:
            features_list = bundled_features
            st.sidebar.info("Список признаков взят из загруженного артефакта (.pkl/.joblib) ✨")
    except Exception as e:
        st.sidebar.error(f"Не удалось загрузить модель: {e}")

if features_file is not None:
    features_source = features_file
elif os.path.exists(DEFAULT_FEATURES_PATH):
    features_source = DEFAULT_FEATURES_PATH
elif os.path.exists(ALT_FEATURES_PATH):
    features_source = ALT_FEATURES_PATH
if features_source is not None:
    try:
        features_list = load_joblib(features_source)
        st.sidebar.success("Список признаков загружен ✅")
        if features_file is None and isinstance(features_source, str):
            st.sidebar.info(f"Использован файл по умолчанию: {features_source}")
    except Exception as e:
        st.sidebar.error(f"Не удалось загрузить список признаков: {e}")

tabs = st.tabs(["EDA", "Predict (CSV)", "Predict (ручной ввод)", "Weights"])


# ---------- TAB 1: EDA ----------
with tabs[0]:
    st.subheader("EDA: быстрый обзор данных")
    if df is None:
        st.info("Загрузи CSV слева, чтобы увидеть EDA.")
    else:
        st.write("Первые строки:")
        st.dataframe(df.head(), use_container_width=True)

        st.write("Описание числовых признаков:")
        try:
            st.dataframe(df.describe(include=[np.number]).T, use_container_width=True)
        except Exception:
            st.warning("Не удалось посчитать describe для числовых признаков.")

        st.write("Пропуски по столбцам:")
        na = df.isna().sum().sort_values(ascending=False)
        st.dataframe(na[na > 0].to_frame("missing"), use_container_width=True)

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) == 0:
            st.warning("В CSV нет числовых столбцов — гистограммы построить не получится.")
        else:
            col = st.selectbox("Выбери числовой столбец для гистограммы", numeric_cols)
            bins = st.slider("bins", 5, 100, 30)

            fig, ax = plt.subplots()
            ax.hist(df[col].dropna().values, bins=bins)
            ax.set_title(f"Гистограмма: {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("count")
            st.pyplot(fig)

            st.write("Корреляция (только числовые):")
            try:
                corr = df[numeric_cols].corr(numeric_only=True)
            except TypeError:
                # pandas < 2.0 fallback
                corr = df[numeric_cols].corr()
            st.dataframe(corr, use_container_width=True)


# ---------- TAB 2: Predict from CSV ----------
with tabs[1]:
    st.subheader("Predict: загрузка CSV → предсказание")
    if model is None:
        st.info("Загрузи модель слева, чтобы делать предсказания.")
    elif df is None:
        st.info("Загрузи CSV слева (признаки), чтобы сделать batch predict.")
    else:
        # пользователь выбирает столбцы-фичи
        default_feats = get_feature_names(model, df, features_list)
        all_cols = df.columns.tolist()

        if default_feats:
            # оставляем только те, что реально есть в df
            default_feats = [c for c in default_feats if c in all_cols]

        selected_features = st.multiselect(
            "Выбери признаки для модели (X)",
            options=all_cols,
            default=default_feats if default_feats else all_cols
        )

        if len(selected_features) == 0:
            st.warning("Выбери хотя бы один признак.")
        else:
            X = df[selected_features].copy()

            # простая обработка: заполняем NaN нулями (для демо)
            # В идеале — тот же препроцессинг, что при обучении!
            X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

            if st.button("Сделать предсказание"):
                try:
                    pred, proba = safe_predict(model, X)

                    out = df.copy()
                    out["prediction"] = pred

                    if proba is not None:
                        # добавим вероятности по классам
                        for k in range(proba.shape[1]):
                            out[f"proba_class_{k}"] = proba[:, k]

                    st.success("Готово ✅")
                    st.dataframe(out.head(50), use_container_width=True)

                    csv_bytes = out.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Скачать результаты CSV",
                        data=csv_bytes,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )
                except Exception as e:
                    st.error(f"Ошибка предсказания: {e}")


# ---------- TAB 3: Manual input ----------
with tabs[2]:
    st.subheader("Predict: ручной ввод одного объекта")
    if model is None:
        st.info("Сначала загрузи модель слева.")
    else:
        # пытаемся понять список признаков
        feats = get_feature_names(model, df, features_list)

        if not feats:
            st.warning("Не удалось определить список признаков. Загрузи features.joblib или CSV с нужными колонками.")
        else:
            st.caption("Введи значения признаков. (Для категориальных фичей нужна такая же обработка, как при обучении.)")

            # создаём форму ввода
            with st.form("manual_form"):
                values: dict = {}
                cols2 = st.columns(2)
                for i, f in enumerate(feats):
                    with cols2[i % 2]:
                        values[f] = st.text_input(f, value="0")

                submitted = st.form_submit_button("Предсказать")

            if submitted:
                # пробуем привести к числам, всё что не число -> 0
                row = {}
                for k, v in values.items():
                    try:
                        row[k] = float(str(v).replace(",", "."))
                    except Exception:
                        row[k] = 0.0

                X_one = pd.DataFrame([row], columns=feats).fillna(0)
                try:
                    pred, proba = safe_predict(model, X_one)
                    st.success(f"Prediction: {pred[0]}")
                    if proba is not None:
                        st.write("Probabilities:")
                        st.write(proba[0])
                except Exception as e:
                    st.error(f"Ошибка предсказания: {e}")


# ---------- TAB 4: Weights ----------
with tabs[3]:
    st.subheader("Визуализация весов модели (coef_)")
    if model is None:
        st.info("Загрузи модель слева.")
    else:
        model_for_weights = unwrap_estimator_for_weights(model)
        if not hasattr(model_for_weights, "coef_"):
            st.warning("У этой модели нет coef_. Нужна линейная модель (линейная/логистическая регрессия и т.п.).")
        else:
            feats = get_feature_names(model, df, features_list)
            coef = np.array(model_for_weights.coef_)
            # если многоклассовая, дадим выбрать класс
            if coef.ndim == 2 and coef.shape[0] > 1:
                cls = st.selectbox("Выбери класс (строку coef_)", list(range(coef.shape[0])))
                coef_1d = coef[cls]
            else:
                coef_1d = coef.reshape(-1)

            if feats is None or len(feats) != len(coef_1d):
                st.warning("Размерность признаков не совпадает. Загрузи правильный features.joblib или CSV с нужными колонками.")
                st.write(f"len(coef)={len(coef_1d)}, len(features)={(len(feats) if feats else None)}")
            else:
                weights = pd.DataFrame({"feature": feats, "weight": coef_1d})
                weights["abs_weight"] = weights["weight"].abs()
                top_n = st.slider("Сколько фич показать (по |весу|)", 5, min(50, len(weights)), min(20, len(weights)))
                w_top = weights.sort_values("abs_weight", ascending=False).head(top_n)

                st.dataframe(w_top[["feature", "weight"]], use_container_width=True)

                fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.3)))
                ax.barh(w_top["feature"][::-1], w_top["weight"][::-1])
                ax.set_title("Top weights (coef_)")
                ax.set_xlabel("weight")
                st.pyplot(fig)
