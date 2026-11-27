import streamlit as st
import pandas as pd
import pickle
import altair as alt
import numpy as np
import sys
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Dashboard Analitik DJPb", layout="wide")
st.title("Dashboard Analitik DJPb")
st.caption("Ringkasan capaian, prediksi, dan indikator kinerja satker.")

# Sidebar Filter
st.sidebar.header("Menu Filter")
opsi = st.sidebar.selectbox("Pilih Model:", ["Klasifikasi", "Regresi"])

BASE_DIR = Path(__file__).resolve().parent
data = pd.read_csv(BASE_DIR / "data" / "02_realisasi_anggaran_klasifikasi.csv")


def make_range_pie_chart(column, title, color):
    intervals = pd.cut(data[column], bins=5, include_lowest=True)
    summary = (
        intervals.value_counts(sort=False)
        .rename_axis("Rentang")
        .reset_index(name="Jumlah satker")
    )
    summary["Rentang"] = summary["Rentang"].map(
        lambda interval: f"{interval.left:.1f} - {interval.right:.1f}"
    )
    summary["Persentase"] = (
        summary["Jumlah satker"] / summary["Jumlah satker"].sum() * 100
    )
    summary["Label"] = summary.apply(
        lambda row: (
            f"{row['Rentang']}\n{row['Jumlah satker']} satker\n"
            f"{row['Persentase']:.1f}%"
        ),
        axis=1,
    )

    pie = (
        alt.Chart(summary)
        .mark_arc(outerRadius=165)
        .encode(
            theta=alt.Theta("Jumlah satker:Q"),
            color=alt.Color("Rentang:N", title=title, scale=alt.Scale(scheme=color)),
            tooltip=[
                "Rentang:N",
                alt.Tooltip("Jumlah satker:Q", title="Jumlah satker"),
                alt.Tooltip("Persentase:Q", title="Persentase", format=".1f"),
            ],
        )
    )
    labels = (
        alt.Chart(summary)
        .mark_text(radius=118, color="white", fontSize=11, fontWeight="bold")
        .encode(
            theta=alt.Theta("Jumlah satker:Q", stack=True),
            text="Label:N",
        )
    )
    return (pie + labels).properties(width=430, height=430, title=title)


tab_prediksi, tab_visualisasi = st.tabs(["Menu Prediksi", "Visualisasi"])

with tab_prediksi:
    if opsi == "Klasifikasi":
        st.header("Prediksi Realisasi Anggaran")
        if st.button("Jalankan Prediksi"):
            try:
                with (BASE_DIR / "models" / "Best_model.pkcls").open("rb") as model_file:
                    model = pickle.load(model_file)

                feature_names = [variable.name for variable in model.domain.attributes]
                features = pd.DataFrame(index=data.index)
                for name in feature_names:
                    if "=" in name:
                        source_column, category = name.split("=", 1)
                        if source_column not in data:
                            raise ValueError(f"Kolom data tidak ditemukan: {source_column}")
                        features[name] = (data[source_column] == category).astype(float)
                    else:
                        if name not in data:
                            raise ValueError(f"Kolom data tidak ditemukan: {name}")
                        values = pd.to_numeric(data[name], errors="coerce")
                        if values.isna().any():
                            raise ValueError(f"Kolom {name} berisi nilai kosong atau non-numerik.")
                        features[name] = values

                output = model.predict(features[feature_names].to_numpy())
                predicted = output[0] if isinstance(output, tuple) else output
                class_values = model.domain.class_var.values
                predicted = np.asarray(predicted)
                if np.issubdtype(predicted.dtype, np.number):
                    predicted = np.asarray(class_values)[predicted.astype(int)]

                result = data.copy()
                actual_column = model.domain.class_var.name
                prediction_column = actual_column + "_prediksi"
                result[prediction_column] = predicted
                st.success("Prediksi berhasil dijalankan.")
                actual_tab, prediction_tab = st.tabs(
                    ["Realisasi aktual 95%", "Prediksi realisasi 95%"]
                )
                with actual_tab:
                    actual_achieved = result[result[actual_column] == "Ya"]
                    actual_not_achieved = result[result[actual_column] != "Ya"]
                    st.metric("Satker aktual mencapai 95%", len(actual_achieved))
                    st.dataframe(actual_achieved, width="stretch", hide_index=True)
                    with st.expander("Lihat satker yang aktual belum mencapai 95%"):
                        st.dataframe(
                            actual_not_achieved,
                            width="stretch",
                            hide_index=True,
                        )

                with prediction_tab:
                    predicted_achieved = result[result[prediction_column] == "Ya"]
                    predicted_not_achieved = result[result[prediction_column] != "Ya"]
                    st.metric("Satker diprediksi mencapai 95%", len(predicted_achieved))
                    st.dataframe(
                        predicted_achieved,
                        width="stretch",
                        hide_index=True,
                    )
                    st.subheader("Scatterplot hasil prediksi")
                    prediction_scatter = (
                        alt.Chart(result)
                        .mark_circle(opacity=0.7, size=100)
                        .encode(
                            x=alt.X("skor_ikpa:Q", title="Skor IKPA"),
                            y=alt.Y(
                                "deviasi_rpd_persen:Q",
                                title="Deviasi RPD (%)",
                            ),
                            color=alt.Color(
                                f"{prediction_column}:N",
                                title="Prediksi realisasi 95%",
                                scale=alt.Scale(
                                    domain=["Tidak", "Ya"],
                                    range=["red", "green"],
                                ),
                            ),
                            tooltip=[
                                "kode_satker:N",
                                "skor_ikpa:Q",
                                "deviasi_rpd_persen:Q",
                                f"{prediction_column}:N",
                            ],
                        )
                        .properties(height=400)
                        .interactive()
                    )
                    st.altair_chart(prediction_scatter, width="stretch")

                    st.subheader("Histogram hasil prediksi")
                    prediction_histogram = (
                        alt.Chart(result)
                        .mark_bar()
                        .encode(
                            x=alt.X(
                                f"{prediction_column}:N",
                                title="Prediksi realisasi 95%",
                                sort=["Tidak", "Ya"],
                            ),
                            y=alt.Y("count():Q", title="Jumlah satker"),
                            color=alt.Color(
                                f"{prediction_column}:N",
                                title="Prediksi realisasi 95%",
                                scale=alt.Scale(
                                    domain=["Tidak", "Ya"],
                                    range=["red", "green"],
                                ),
                            ),
                            tooltip=[alt.Tooltip("count():Q", title="Jumlah satker")],
                        )
                        .properties(height=350)
                    )
                    st.altair_chart(prediction_histogram, width="stretch")
                    with st.expander("Lihat satker yang diprediksi belum mencapai 95%"):
                        st.dataframe(
                            predicted_not_achieved,
                            width="stretch",
                            hide_index=True,
                        )
            except ModuleNotFoundError as exc:
                if exc.name == "Orange":
                    st.error(f"Orange3 belum terpasang pada Python Streamlit: {sys.executable}")
                    requirements_path = BASE_DIR / "requirements.txt"
                    st.code(f'"{sys.executable}" -m pip install -r "{requirements_path}"')
                    st.caption("Setelah instalasi, mulai ulang aplikasi.")
                else:
                    raise
            except (OSError, ValueError, KeyError, TypeError) as exc:
                st.error(f"Gagal menjalankan prediksi: {exc}")
    else:
        st.header("Prediksi Model Regresi")
        targets = {
            "Skor IKPA": "skor_ikpa",
            "Deviasi RPD (%)": "deviasi_rpd_persen",
        }
        target_label = st.selectbox(
            "Pilih nilai yang akan diprediksi:",
            list(targets),
        )
        target = targets[target_label]
        st.caption("Prediksi dihitung dengan validasi silang 5-fold pada data satker.")
        if st.button("Jalankan Prediksi"):
            try:
                features = data.drop(
                    columns=[target, "kode_satker", "realisasi_tercapai_95persen"],
                    errors="ignore",
                )
                categorical_columns = features.select_dtypes(
                    include=["object", "category", "str"]
                ).columns.tolist()
                preprocessor = ColumnTransformer(
                    [
                        (
                            "kategori",
                            OneHotEncoder(handle_unknown="ignore"),
                            categorical_columns,
                        )
                    ],
                    remainder="passthrough",
                )
                regressor = make_pipeline(
                    preprocessor,
                    RandomForestRegressor(
                        n_estimators=100,
                        random_state=42,
                        n_jobs=1,
                    ),
                )
                predictions = cross_val_predict(
                    regressor,
                    features,
                    data[target],
                    cv=KFold(n_splits=5, shuffle=True, random_state=42),
                    n_jobs=-1,
                )
                mae = mean_absolute_error(data[target], predictions)
                rmse = np.sqrt(mean_squared_error(data[target], predictions))
                r_squared = r2_score(data[target], predictions)

                result = data.copy()
                prediction_column = f"{target}_prediksi"
                result[prediction_column] = predictions
                st.success(f"Prediksi {target_label} berhasil dijalankan.")
                metric_columns = st.columns(3)
                metric_columns[0].metric("MAE", f"{mae:.2f}")
                metric_columns[1].metric("RMSE", f"{rmse:.2f}")
                metric_columns[2].metric("R²", f"{r_squared:.3f}")
                st.dataframe(
                    result[["kode_satker", target, prediction_column]],
                    width="stretch",
                    hide_index=True,
                )
            except (ValueError, KeyError, TypeError) as exc:
                st.error(f"Gagal menjalankan prediksi regresi: {exc}")

with tab_visualisasi:
    if opsi == "Klasifikasi":
        st.header("Visualisasi Model Klasifikasi")
        st.markdown(
            "Grafik klasifikasi menampilkan pencapaian aktual realisasi 95% setiap satker."
        )

        chart = (
            alt.Chart(data)
            .mark_circle(opacity=0.7, size=100)
            .encode(
                x=alt.X(
                    "skor_ikpa",
                    title="Skor IKPA",
                    scale=alt.Scale(domain=[70, 100]),
                ),
                y=alt.Y("deviasi_rpd_persen", title="Deviasi RPD (%)"),
                color=alt.Color(
                    "realisasi_tercapai_95persen:N",
                    title="Realisasi Tercapai 95%",
                    scale=alt.Scale(domain=["Tidak", "Ya"], range=["red", "green"]),
                ),
                tooltip=[
                    "kode_satker",
                    "tipe_satker",
                    "skor_ikpa",
                    "deviasi_rpd_persen",
                    "realisasi_tercapai_95persen",
                ],
            )
            .properties(width=900, height=550)
            .interactive()
        )
        st.altair_chart(chart, width=900)

        st.header("Pie Chart Capaian Realisasi 95%")
        classification_pie_data = (
            data["realisasi_tercapai_95persen"]
            .value_counts()
            .reindex(["Tidak", "Ya"], fill_value=0)
            .rename_axis("Capaian")
            .reset_index(name="Jumlah satker")
        )
        classification_pie_data["Persentase"] = (
            classification_pie_data["Jumlah satker"]
            / classification_pie_data["Jumlah satker"].sum()
            * 100
        )
        classification_pie_data["Label"] = classification_pie_data.apply(
            lambda row: (
                f"{row['Jumlah satker']} satker\n"
                f"{row['Persentase']:.1f}%"
            ),
            axis=1,
        )
        classification_pie = (
            alt.Chart(classification_pie_data)
            .mark_arc(outerRadius=150)
            .encode(
                theta=alt.Theta("Jumlah satker:Q"),
                color=alt.Color(
                    "Capaian:N",
                    title="Realisasi Tercapai 95%",
                    scale=alt.Scale(domain=["Tidak", "Ya"], range=["red", "green"]),
                ),
                tooltip=[
                    "Capaian:N",
                    alt.Tooltip("Jumlah satker:Q", title="Jumlah satker"),
                    alt.Tooltip("Persentase:Q", title="Persentase", format=".1f"),
                ],
            )
            .properties(width=600, height=430, title="Jumlah dan persentase satker")
            + alt.Chart(classification_pie_data)
            .mark_text(radius=112, color="white", fontSize=14, fontWeight="bold")
            .encode(
                theta=alt.Theta("Jumlah satker:Q", stack=True),
                text="Label:N",
            )
        )
        st.altair_chart(classification_pie, width="stretch")

        st.header("Rentang Skor IKPA dan Deviasi RPD")
        ikpa_pie, deviasi_pie = st.columns(2, gap="large")
        with ikpa_pie:
            st.altair_chart(
                make_range_pie_chart("skor_ikpa", "Rentang Skor IKPA", "greens"),
                width="stretch",
            )
        with deviasi_pie:
            st.altair_chart(
                make_range_pie_chart(
                    "deviasi_rpd_persen",
                    "Rentang Deviasi RPD (%)",
                    "oranges",
                ),
                width="stretch",
            )

        st.header("Histogram skor IKPA")
        histogram = (
            alt.Chart(data)
            .mark_bar()
            .encode(
                x=alt.X(
                    "skor_ikpa:Q",
                    bin=alt.Bin(maxbins=20),
                    title="Skor IKPA",
                ),
                y=alt.Y("count():Q", title="Jumlah satker"),
                tooltip=[alt.Tooltip("count():Q", title="Jumlah satker")],
            )
            .properties(width=900, height=400)
        )
        st.altair_chart(histogram, width=900)

        ranking = data[
            ["kode_satker", "nama_kementerian", "provinsi", "skor_ikpa"]
        ].copy()
        ranking.insert(
            0,
            "Peringkat",
            ranking["skor_ikpa"].rank(method="min", ascending=False).astype(int),
        )
        ranking = ranking.sort_values(
            ["Peringkat", "kode_satker"], ascending=[True, True]
        )
        top_satker = ranking.head(10)

        st.header("Peringkat IKPA Satker")
        ranking_chart = (
            alt.Chart(top_satker)
            .mark_bar(color="#2E8B57")
            .encode(
                x=alt.X(
                    "skor_ikpa:Q",
                    title="Skor IKPA",
                    scale=alt.Scale(domain=[0, 100]),
                ),
                y=alt.Y("kode_satker:N", sort="-x", title="Kode Satker"),
                tooltip=[
                    "Peringkat:Q",
                    "kode_satker:N",
                    "nama_kementerian:N",
                    "provinsi:N",
                    "skor_ikpa:Q",
                ],
            )
            .properties(width=900, height=360)
        )
        st.altair_chart(ranking_chart, width=900)
        st.dataframe(top_satker, width="stretch", hide_index=True)

        with st.expander("Lihat peringkat semua satker"):
            st.dataframe(ranking, width="stretch", hide_index=True)
    else:
        st.header("Visualisasi Model Regresi")
        regression_targets = {
            "Skor IKPA": ("skor_ikpa", "Deviasi RPD (%)", "deviasi_rpd_persen"),
            "Deviasi RPD (%)": ("deviasi_rpd_persen", "Skor IKPA", "skor_ikpa"),
        }
        target_label = st.selectbox(
            "Pilih target regresi untuk divisualisasikan:",
            list(regression_targets),
            key="visualisasi_target_regresi",
        )
        target, feature_label, feature = regression_targets[target_label]
        st.caption(
            f"Visualisasi data aktual untuk target {target_label}; "
            "grafik ini terpisah dari hasil prediksi regresi."
        )

        regression_scatter = (
            alt.Chart(data)
            .mark_circle(opacity=0.7, size=100, color="#2E8B57")
            .encode(
                x=alt.X(f"{feature}:Q", title=feature_label),
                y=alt.Y(f"{target}:Q", title=target_label),
                tooltip=[
                    "kode_satker:N",
                    f"{feature}:Q",
                    f"{target}:Q",
                ],
            )
            .properties(height=450)
            .interactive()
        )
        st.subheader(f"{target_label} berdasarkan {feature_label}")
        st.altair_chart(regression_scatter, width="stretch")

        regression_histogram = (
            alt.Chart(data)
            .mark_bar(color="#4C78A8")
            .encode(
                x=alt.X(
                    f"{target}:Q",
                    bin=alt.Bin(maxbins=20),
                    title=target_label,
                ),
                y=alt.Y("count():Q", title="Jumlah satker"),
                tooltip=[alt.Tooltip("count():Q", title="Jumlah satker")],
            )
            .properties(height=400)
        )
        st.subheader(f"Distribusi {target_label}")
        st.altair_chart(regression_histogram, width="stretch")

        st.subheader("Pie Chart Rentang Skor IKPA dan Deviasi RPD")
        ikpa_pie, deviasi_pie = st.columns(2, gap="large")
        with ikpa_pie:
            st.altair_chart(
                make_range_pie_chart("skor_ikpa", "Rentang Skor IKPA", "greens"),
                width="stretch",
            )
        with deviasi_pie:
            st.altair_chart(
                make_range_pie_chart(
                    "deviasi_rpd_persen",
                    "Rentang Deviasi RPD (%)",
                    "oranges",
                ),
                width="stretch",
            )