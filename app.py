import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import altair as alt

# =============================
# Page Config
# =============================
st.set_page_config(
    page_title="SDN DDoS Detection System",
    layout="wide"
)

# =============================
# Custom Cyber Minimal CSS
# =============================
st.markdown("""
<style>
body {
    background-color: #0b0f19;
    color: #ffffff;
    font-family: 'Segoe UI', sans-serif;
}
.block-container {
    padding-top: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}
h1, h2, h3 {
    color: #00ffe1;
    font-weight: 600;
}
.metric-container {
    background-color: #111827;
    border-radius: 12px;
    padding: 15px;
    box-shadow: 0 0 15px rgba(0, 255, 225, 0.1);
}
.stDataFrame {
    background-color: #020617;
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)

# =============================
# Header with Logo
# =============================
col_logo, col_title = st.columns([1, 6])

with col_logo:
    # Scale width only; preserves full logo
    st.image("lionlogo.png", width=180)

with col_title:
    st.markdown(
        "<h1>SDN DDoS Detection System</h1>"
        "<p style='color:#9ca3af'>AI-Powered Intrusion Detection for Software-Defined Networks</p>",
        unsafe_allow_html=True
    )

st.markdown("---")

st.write(
    "Upload a **CICFlowMeter CSV file** (PCAP → CSV). "
    "The system will classify traffic as **Benign** or **Attack (DDoS)**."
)

# =============================
# Load Model & Features
# =============================
@st.cache_resource
def load_model():
    model = joblib.load("xgb_ddos_model.pkl")
    with open("features.json", "r") as f:
        features = json.load(f)
    return model, features

model, FEATURE_LIST = load_model()

# =============================
# File Upload
# =============================
uploaded_file = st.file_uploader(
    "📂 Upload Network Flow Dataset",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.success("✅ Dataset loaded successfully")
    st.write("📌 Dataset shape:", df.shape)

    # =============================
    # Preprocessing
    # =============================
    df_original = df.copy()

    if "Label" in df.columns:
        df = df.drop(columns=["Label"])

    df = df.select_dtypes(include=[np.number])

    for feature in FEATURE_LIST:
        if feature not in df.columns:
            df[feature] = 0

    df = df[FEATURE_LIST]
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    df = df.clip(-1e9, 1e9)

    # =============================
    # Prediction
    # =============================
    st.write("🔍 Running DDoS detection...")
    preds = model.predict(df)

    df_original["Prediction"] = preds
    df_original["Prediction"] = df_original["Prediction"].map(
        {0: "Benign", 1: "Attack"}
    )

    # =============================
    # Results Summary
    # =============================
    total = len(df_original)
    benign = (df_original["Prediction"] == "Benign").sum()
    attack = (df_original["Prediction"] == "Attack").sum()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Flows", total)
    with col2:
        st.metric("Benign Traffic", benign)
    with col3:
        st.metric("⚠️ Attack Traffic", attack)

    # =============================
    # Visualization (Cyber-Themed)
    # =============================
    st.subheader("📊 Traffic Classification Overview")

    chart_df = pd.DataFrame({
        "Traffic Type": ["Benign", "Attack"],
        "Count": [benign, attack]
    })

    # Altair Bar Chart - Wider, closer bars
    bar_chart = alt.Chart(chart_df).mark_bar(
        size=120,  # wider bars
        cornerRadiusTopLeft=6,
        cornerRadiusTopRight=6
    ).encode(
        x=alt.X(
            "Traffic Type:N",
            title="Traffic Type",
            axis=alt.Axis(labelColor="#9ca3af", titleColor="#9ca3af")
        ),
        y=alt.Y(
            "Count:Q",
            title="Number of Flows",
            axis=alt.Axis(labelColor="#9ca3af", titleColor="#9ca3af")
        ),
        color=alt.Color(
            "Traffic Type:N",
            scale=alt.Scale(
                domain=["Benign", "Attack"],
                range=["#22c55e", "#ef4444"]  # green / red
            ),
            legend=None
        ),
        tooltip=["Traffic Type", "Count"]
    ).properties(
        height=420,
        width=500  # better fit, bars closer
    ).configure_view(
        strokeWidth=0
    ).configure_axis(
        gridColor="#1f2937"
    )

    st.altair_chart(bar_chart, use_container_width=True)

    # =============================
    # Preview Results
    # =============================
    st.subheader("🧾 Sample Classification Output")
    st.dataframe(df_original.head(50), use_container_width=True)

    # =============================
    # Download Results
    # =============================
    csv = df_original.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Detection Results",
        csv,
        "ddos_detection_results.csv",
        "text/csv"
    )

else:
    st.info("👆 Upload a CICFlowMeter CSV file to start detection.")
