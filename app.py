# =====================================================================
# app.py - Aplikasi web prediksi Streamlit dengan Kurva Model & Dataset
# Jalankan dengan:  streamlit run app.py
# =====================================================================
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

# ------------------------- Konfigurasi Halaman -----------------------
st.set_page_config(
    page_title="Prediksi Regresi Linear",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- Kustomisasi CSS ---------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1100px;
    }

    .hero-banner {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.18);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        margin: 0 0 0.5rem 0;
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.25;
    }
    .hero-banner p {
        color: #E0E7FF;
        margin: 0;
        font-size: 1rem;
        line-height: 1.5;
    }

    .result-card {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border: 1px solid #6EE7B7;
        border-left: 6px solid #059669;
        border-radius: 14px;
        padding: 1.5rem 1.8rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .result-label {
        color: #065F46;
        font-size: 0.95rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
    }
    .result-value {
        color: #064E3B;
        font-size: 2.3rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0;
    }
    .result-sub {
        color: #047857;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }

    .warning-card {
        background: #FFFBEB;
        border: 1px solid #FCD34D;
        border-left: 6px solid #D97706;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
        color: #92400E;
    }

    div.stFormSubmitButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 1.2rem;
        transition: all 0.2s ease-in-out;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------- Pemuatan Model & Data ---------------------
@st.cache_resource
def muat_berkas():
    model = joblib.load("model_terpilih.joblib")
    with open("metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


@st.cache_data
def cari_dataset_lokal():
    """Mencari file .csv di folder proyek (misal dataset.csv)."""
    folder = Path(".")
    kandidat = sorted(folder.glob("*.csv"))
    if kandidat:
        return pd.read_csv(kandidat[0]), kandidat[0].name
    return None, None


model, meta = muat_berkas()


def label(nama):
    """Nama kolom yang ramah dibaca; jatuh ke nama aslinya bila tak ada."""
    return meta.get("label_kolom", {}).get(nama, nama)


def masukan_default():
    """Nilai awal (median untuk numerik, opsi pertama untuk kategorik)."""
    data = {}
    for nama in meta.get("kolom_numerik", []):
        batas = meta["rentang_numerik"][nama]
        data[nama] = int(batas["median"]) if batas.get("bulat") else float(batas["median"])
    for nama in meta.get("kolom_kategorik", []):
        data[nama] = meta["kategori_opsi"][nama][0]
    return data


# Inisialisasi session state agar kurva tidak hilang saat dropdown diubah
if "masukan_terakhir" not in st.session_state:
    st.session_state.masukan_terakhir = masukan_default()
if "hasil_terakhir" not in st.session_state:
    st.session_state.hasil_terakhir = None


# ------------------------- Hero Header -------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>📈 {meta['judul_aplikasi']}</h1>
        <p>
            Aplikasi ini memperkirakan <strong>{meta['label_target']}</strong>
            dalam satuan <strong>{meta['satuan_target']}</strong> menggunakan model
            Regresi Linear yang dilatih pada data publik Kaggle.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------- Sidebar: Info Model -----------------------
with st.sidebar:
    st.markdown("## 🤖 Tentang Model")
    st.caption("Ringkasan performa evaluasi pada data uji:")

    metrik = meta["metrik_uji"]
    st.metric(label="R² Score (Data Uji)", value=f"{metrik['r2']:.4f}")
    st.metric(
        label="MAE (Rata-rata Kesalahan)",
        value=f"{metrik['mae']:,.2f}",
        delta=meta["satuan_target"],
        delta_color="off",
    )
    st.metric(
        label="RMSE",
        value=f"{metrik['rmse']:,.2f}",
        delta=meta["satuan_target"],
        delta_color="off",
    )

    st.divider()
    st.markdown("### 📋 Informasi Teknis")
    st.markdown(f"- **Dilatih pada:** {meta['tanggal_latih']}")
    st.markdown(f"- **Library:** scikit-learn `{meta['versi_sklearn']}`")
    st.link_button(
        "🔗 Lihat Sumber Dataset",
        url=meta["sumber_dataset"],
        use_container_width=True,
    )

# ------------------------- Navigasi Tab ------------------------------
tab_prediksi, tab_dataset = st.tabs(
    ["🎯 Prediksi & Kurva Model", "📊 Kurva Dataset Asli"]
)

# =====================================================================
# TAB 1: FORMULIR PREDIKSI & KURVA SENSITIVITAS MODEL
# =====================================================================
with tab_prediksi:
    with st.form("formulir_prediksi"):
        st.subheader("📝 Masukkan Data Prediksi")
        st.caption("Sesuaikan nilai parameter di bawah ini, lalu tekan tombol hitung.")
        masukan = {}

        kolom_numerik = meta.get("kolom_numerik", [])
        kolom_kategorik = meta.get("kolom_kategorik", [])

        if kolom_numerik:
            st.markdown("#### Parameter Numerik")
            cols_num = st.columns(2)
            for idx, nama in enumerate(kolom_numerik):
                batas = meta["rentang_numerik"][nama]
                with cols_num[idx % 2]:
                    if batas.get("bulat"):
                        masukan[nama] = st.number_input(
                            label=label(nama),
                            min_value=int(batas["min"]),
                            max_value=int(batas["max"]),
                            value=int(st.session_state.masukan_terakhir[nama]),
                            step=1,
                        )
                    else:
                        masukan[nama] = st.number_input(
                            label=label(nama),
                            min_value=float(batas["min"]),
                            max_value=float(batas["max"]),
                            value=float(st.session_state.masukan_terakhir[nama]),
                            step=0.1,
                            format="%.2f",
                        )

        if kolom_kategorik:
            if kolom_numerik:
                st.divider()
            st.markdown("#### Parameter Kategorik")
            cols_kat = st.columns(2)
            for idx, nama in enumerate(kolom_kategorik):
                opsi = meta["kategori_opsi"][nama]
                nilai_awal = st.session_state.masukan_terakhir[nama]
                indeks_awal = opsi.index(nilai_awal) if nilai_awal in opsi else 0
                with cols_kat[idx % 2]:
                    masukan[nama] = st.selectbox(
                        label=label(nama),
                        options=opsi,
                        index=indeks_awal,
                    )

        st.markdown("")
        tombol = st.form_submit_button(
            "🚀 Hitung Prediksi",
            type="primary",
            use_container_width=True,
        )

    urutan = meta["kolom_numerik"] + meta["kolom_kategorik"]
    mae = meta["metrik_uji"]["mae"]

    if tombol:
        baris = pd.DataFrame([masukan])[urutan]
        hasil = float(model.predict(baris)[0])
        st.session_state.masukan_terakhir = masukan.copy()
        st.session_state.hasil_terakhir = hasil

    # Tampilkan hasil jika sudah pernah menghitung
    if st.session_state.hasil_terakhir is not None:
        hasil = st.session_state.hasil_terakhir
        baris_terakhir = pd.DataFrame([st.session_state.masukan_terakhir])[urutan]

        if hasil < 0:
            st.markdown(
                f"""
                <div class="warning-card">
                    <strong>⚠️ Peringatan: Nilai Prediksi Negatif ({hasil:,.2f} {meta['satuan_target']})</strong><br><br>
                    Regresi Linear tidak memiliki batas bawah, sehingga kombinasi masukan yang ekstrem
                    dapat keluar dari rentang yang masuk akal. Perlakukan hasil ini sebagai
                    <em>'mendekati nilai terendah'</em>, bukan sebagai angka yang sahih.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Perkiraan {meta['label_target']}</div>
                    <div class="result-value">{hasil:,.2f} {meta['satuan_target']}</div>
                    <div class="result-sub">
                        Estimasi rentang kesalahan (MAE): ±{mae:,.2f} {meta['satuan_target']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            f"ℹ️ Rata-rata kesalahan model pada data uji adalah ±{mae:,.2f} "
            f"{meta['satuan_target']} (MAE). Angka di atas adalah perkiraan, "
            "bukan kepastian, dan bukan nasihat keuangan."
        )

        with st.expander("🔍 Lihat data yang dikirim ke model"):
            st.dataframe(baris_terakhir, use_container_width=True, hide_index=True)

    # ------------------------- Kurva Sensitivitas Model --------------
    if kolom_numerik:
        st.divider()
        st.subheader("📈 Kurva Hubungan Fitur terhadap Prediksi")
        st.caption(
            "Menunjukkan bagaimana perubahan satu variabel numerik (dari nilai minimum ke maksimum "
            "dataset) memengaruhi hasil prediksi, sementara variabel lainnya dijaga tetap."
        )

        fitur_x = st.selectbox(
            "Pilih variabel sumbu X:",
            options=kolom_numerik,
            format_func=label,
            key="pilih_fitur_kurva",
        )

        batas_x = meta["rentang_numerik"][fitur_x]
        titik_x = np.linspace(float(batas_x["min"]), float(batas_x["max"]), 50)

        # Bangun tabel simulasi dengan parameter lain tetap sesuai input terakhir
        simulasi_rows = []
        basis = st.session_state.masukan_terakhir
        for val in titik_x:
            row = basis.copy()
            row[fitur_x] = int(round(val)) if batas_x.get("bulat") else float(val)
            simulasi_rows.append(row)

        df_sim = pd.DataFrame(simulasi_rows)[urutan]
        pred_sim = model.predict(df_sim)

        df_kurva = pd.DataFrame(
            {
                "x": titik_x,
                "prediksi": pred_sim,
                "bawah": pred_sim - mae,
                "atas": pred_sim + mae,
            }
        )

        # Posisi titik input pengguna saat ini
        x_user = float(basis[fitur_x])
        y_user = float(model.predict(pd.DataFrame([basis])[urutan])[0])
        df_titik = pd.DataFrame({"x": [x_user], "prediksi": [y_user]})

        label_x = label(fitur_x)
        label_y = f"{meta['label_target']} ({meta['satuan_target']})"

        pita_mae = (
            alt.Chart(df_kurva)
            .mark_area(opacity=0.2, color="#2563EB")
            .encode(
                x=alt.X("x:Q", title=label_x),
                y=alt.Y("bawah:Q", title=label_y),
                y2="atas:Q",
            )
        )

        garis_kurva = (
            alt.Chart(df_kurva)
            .mark_line(color="#1D4ED8", strokeWidth=3)
            .encode(
                x=alt.X("x:Q", title=label_x),
                y=alt.Y("prediksi:Q", title=label_y),
                tooltip=[
                    alt.Tooltip("x:Q", title=label_x, format=",.2f"),
                    alt.Tooltip("prediksi:Q", title="Prediksi", format=",.2f"),
                ],
            )
        )

        titik_pengguna = (
            alt.Chart(df_titik)
            .mark_point(color="#DC2626", size=140, filled=True)
            .encode(
                x="x:Q",
                y="prediksi:Q",
                tooltip=[
                    alt.Tooltip("x:Q", title=f"Input Anda ({label_x})", format=",.2f"),
                    alt.Tooltip("prediksi:Q", title="Hasil Prediksi", format=",.2f"),
                ],
            )
        )

        chart_sensitivitas = (
            (pita_mae + garis_kurva + titik_pengguna)
            .properties(height=360)
            .interactive()
        )

        st.altair_chart(chart_sensitivitas, use_container_width=True)
        st.caption(
            "🔵 Garis biru = kurva prediksi model | 🟦 Area arsir = rentang kesalahan ±MAE | "
            "🔴 Titik merah = posisi nilai masukan Anda saat ini."
        )

# =====================================================================
# TAB 2: KURVA DARI DATASET ASLI (CSV)
# =====================================================================
with tab_dataset:
    st.subheader("📊 Visualisasi Kurva Dataset Asli")

    df_dataset, nama_file_lokal = cari_dataset_lokal()

    if df_dataset is not None:
        st.success(f"Dataset lokal terdeteksi otomatis: **`{nama_file_lokal}`** ({len(df_dataset):,} baris)")
    else:
        st.info(
            "File dataset (`.csv`) belum ditemukan di repositori. Anda dapat menambahkan file CSV "
            "ke repositori GitHub (misalnya `dataset.csv`) agar otomatis dimuat, atau unggah langsung di bawah ini."
        )
        berkas_unggah = st.file_uploader(
            "Unggah file dataset (.csv)",
            type=["csv"],
        )
        if berkas_unggah is not None:
            df_dataset = pd.read_csv(berkas_unggah)
            st.success(f"Berhasil memuat **`{berkas_unggah.name}`** ({len(df_dataset):,} baris)")

    if df_dataset is not None:
        kolom_num_df = df_dataset.select_dtypes(include=[np.number]).columns.tolist()

        if not kolom_num_df:
            st.warning("Dataset tidak memiliki kolom numerik untuk divisualisasikan.")
        else:
            # Batasi sampel jika data sangat besar agar grafik tetap ringan
            df_plot = (
                df_dataset.sample(n=3000, random_state=42)
                if len(df_dataset) > 3000
                else df_dataset
            )

            col_kiri, col_kanan = st.columns(2)

            # --- Kurva 1: Kurva Distribusi (Density / KDE) ---
            with col_kiri:
                st.markdown("#### 1. Kurva Distribusi Data")
                kolom_dist = st.selectbox(
                    "Pilih kolom untuk kurva distribusi:",
                    options=kolom_num_df,
                    format_func=label,
                    key="kolom_dist",
                )
                df_dist = df_plot[[kolom_dist]].dropna()
                chart_dist = (
                    alt.Chart(df_dist)
                    .transform_density(
                        kolom_dist,
                        as_=[kolom_dist, "Kepadatan"],
                    )
                    .mark_area(
                        color="#3B82F6",
                        opacity=0.35,
                        line={"color": "#1D4ED8", "strokeWidth": 2.5},
                    )
                    .encode(
                        x=alt.X(f"{kolom_dist}:Q", title=label(kolom_dist)),
                        y=alt.Y("Kepadatan:Q", title="Kepadatan (Density)"),
                        tooltip=[
                            alt.Tooltip(f"{kolom_dist}:Q", title=label(kolom_dist), format=",.2f"),
                            alt.Tooltip("Kepadatan:Q", title="Density", format=".4f"),
                        ],
                    )
                    .properties(height=320)
                    .interactive()
                )
                st.altair_chart(chart_dist, use_container_width=True)

            # --- Kurva 2: Scatter Plot + Garis Kurva Regresi ---
            with col_kanan:
                st.markdown("#### 2. Sebaran & Garis Tren Regresi")
                if len(kolom_num_df) >= 2:
                    c1, c2 = st.columns(2)
                    with c1:
                        x_ds = st.selectbox(
                            "Sumbu X:",
                            options=kolom_num_df,
                            index=0,
                            format_func=label,
                            key="x_ds",
                        )
                    with c2:
                        y_ds = st.selectbox(
                            "Sumbu Y:",
                            options=kolom_num_df,
                            index=len(kolom_num_df) - 1,
                            format_func=label,
                            key="y_ds",
                        )

                    df_xy = df_plot[[x_ds, y_ds]].dropna()
                    titik_sebaran = (
                        alt.Chart(df_xy)
                        .mark_circle(size=45, opacity=0.45, color="#2563EB")
                        .encode(
                            x=alt.X(f"{x_ds}:Q", title=label(x_ds)),
                            y=alt.Y(f"{y_ds}:Q", title=label(y_ds)),
                            tooltip=[
                                alt.Tooltip(f"{x_ds}:Q", title=label(x_ds), format=",.2f"),
                                alt.Tooltip(f"{y_ds}:Q", title=label(y_ds), format=",.2f"),
                            ],
                        )
                    )

                    garis_regresi = (
                        titik_sebaran.transform_regression(x_ds, y_ds)
                        .mark_line(color="#DC2626", strokeWidth=3)
                    )

                    chart_reg = (
                        (titik_sebaran + garis_regresi)
                        .properties(height=320)
                        .interactive()
                    )
                    st.altair_chart(chart_reg, use_container_width=True)
                else:
                    st.info("Dibutuhkan minimal 2 kolom numerik untuk menampilkan grafik sebaran dan garis regresi.")

            with st.expander("📋 Lihat pratinjau dataset (10 baris pertama)"):
                st.dataframe(df_dataset.head(10), use_container_width=True)
