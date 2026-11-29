# =====================================================================
# app.py - Aplikasi web prediksi dengan Streamlit (Tampilan Modern)
# Jalankan dengan:  streamlit run app.py
# =====================================================================
import json
import joblib
import pandas as pd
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
    /* Ruang atas halaman agar lebih proporsional */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1050px;
    }

    /* Hero banner di bagian atas */
    .hero-banner {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.8rem;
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

    /* Kartu hasil prediksi */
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

    /* Kartu peringatan nilai negatif */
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

    /* Styling tombol submit */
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


# @st.cache_resource membuat model dimuat sekali saja, bukan setiap kali
# pengguna menekan tombol.
@st.cache_resource
def muat_berkas():
    model = joblib.load("model_terpilih.joblib")
    with open("metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


model, meta = muat_berkas()


def label(nama):
    """Nama kolom yang ramah dibaca; jatuh ke nama aslinya bila tak ada."""
    return meta.get("label_kolom", {}).get(nama, nama)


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

# ------------------------- Informasi Model (Sidebar) -----------------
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

# ------------------------- Formulir Masukan --------------------------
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
                        value=int(batas["median"]),
                        step=1,
                    )
                else:
                    masukan[nama] = st.number_input(
                        label=label(nama),
                        min_value=float(batas["min"]),
                        max_value=float(batas["max"]),
                        value=float(batas["median"]),
                        step=0.1,
                        format="%.2f",
                    )

    if kolom_kategorik:
        if kolom_numerik:
            st.divider()
        st.markdown("#### Parameter Kategorik")
        cols_kat = st.columns(2)
        for idx, nama in enumerate(kolom_kategorik):
            with cols_kat[idx % 2]:
                masukan[nama] = st.selectbox(
                    label=label(nama),
                    options=meta["kategori_opsi"][nama],
                )

    st.markdown("")
    tombol = st.form_submit_button(
        "🚀 Hitung Prediksi",
        type="primary",
        use_container_width=True,
    )

# ------------------------- Proses Prediksi ---------------------------
if tombol:
    urutan = meta["kolom_numerik"] + meta["kolom_kategorik"]
    baris = pd.DataFrame([masukan])[urutan]

    hasil = float(model.predict(baris)[0])
    mae = meta["metrik_uji"]["mae"]

    # Regresi Linear tidak dibatasi: pada kombinasi masukan ekstrem ia dapat
    # menghasilkan nilai negatif, padahal target tidak mungkin negatif.
    # Nilai negatif ditampilkan sebagai peringatan, bukan disembunyikan.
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
        st.dataframe(baris, use_container_width=True, hide_index=True)
