# app.py (Presentation Ready with Theme Toggle, Clean Header & Compact Inputs)
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import time

# ===== PAGE CONFIG =====
st.set_page_config(page_title="Breast Cancer Predictor", page_icon="🔬", layout="wide")

# ===== INIT THEME IN SESSION STATE =====
if "theme" not in st.session_state:
    st.session_state.theme = "Light"

# ===== THEME TOGGLE =====
col1, col2 = st.columns([0.9, 0.1])
with col2:
    if st.button("🌙" if st.session_state.theme == "Light" else "🌞"):
        st.session_state.theme = "Dark" if st.session_state.theme == "Light" else "Light"

theme = st.session_state.theme

if theme == "Dark":
    bg_color = "#0d1b2a"
    text_color = "#e0e1dd"
    accent_color = "#00b4d8"
    plotly_template = "plotly_dark"
else:
    bg_color = "#e6f7f8"
    text_color = "#023e58"
    accent_color = "#007f91"
    plotly_template = "plotly_white"

# ===== CUSTOM STYLING =====
st.markdown(f"""
<style>
.stApp {{
    background-color: {bg_color};
    color: {text_color};
    transition: all 0.3s ease-in-out;
}}
h1 {{
    text-align: center;
    color: {accent_color} !important;
    animation: fadeInDown 1s ease-in-out;
}}
h2 {{
    text-align: center;
    color: {accent_color} !important;
    font-weight: 400;
    animation: fadeInUp 1s ease-in-out;
}}
.teal-label {{
    color: teal !important;
    font-weight: 600;
    margin-bottom: 0px !important;
}}
/* Remove extra space above/below inputs */
.stNumberInput label {{
    margin-bottom: 0px !important;
}}
div[data-baseweb="input"] {{
    margin-top: 0px !important;
    margin-bottom: 4px !important;
}}
/* Remove underline & clean up input box */
input[type=number] {{
    border: none !important;
    border-radius: 6px !important;
    padding: 6px 8px !important;
    outline: none !important;
    box-shadow: none !important;
    background-color: rgba(255, 255, 255, 0.1);
    color: white;
}}
@keyframes fadeInDown {{
    from {{opacity: 0; transform: translateY(-20px);}}
    to {{opacity: 1; transform: translateY(0);}}
}}
@keyframes fadeInUp {{
    from {{opacity: 0; transform: translateY(20px);}}
    to {{opacity: 1; transform: translateY(0);}}
}}
[data-testid="stForm"] {{
    background-color: rgba(255, 255, 255, 0.08);
    padding: 20px;
    border-radius: 12px;
}}
.stSuccess {{
    background-color: rgba(0, 255, 200, 0.1);
    border-left: 5px solid {accent_color};
}}
.stError {{
    background-color: rgba(255, 77, 109, 0.1);
    border-left: 5px solid #ff4d6d;
}}
button[kind="primary"] {{
    background-color: {accent_color} !important;
    color: white !important;
    border-radius: 8px !important;
}}
</style>
""", unsafe_allow_html=True)

# ===== LOAD MODEL =====
w = np.load("weights.npy")
b = np.load("bias.npy")

# Load dataset for feature names & normalization
data = pd.read_csv("data.csv")
data.drop(['Unnamed: 32', 'id'], axis=1, inplace=True)
data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})
feature_names = data.drop('diagnosis', axis=1).columns.tolist()
X_full = data[feature_names]
X_min, X_max = X_full.min(), X_full.max()
y_full = data["diagnosis"].values

# ===== PRETTIFY LABELS =====
def prettify_label(label):
    label = label.replace("_", " ").title()
    if label.startswith("Mean "):
        label = label.replace("Mean ", "")
    return label

# ===== HEADER =====
st.markdown("<h1>🔬 Breast Cancer Detection Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<h2>AI-powered Logistic Regression Model (NumPy)</h2>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; max-width:800px; margin:auto;'>"
    "Predicts whether a tumor is <b>Malignant</b> or <b>Benign</b> "
    "based on cell nuclei measurements."
    "</p>",
    unsafe_allow_html=True
)

# ===== LAYOUT =====
col1, col2 = st.columns([2, 2])

# ===== INPUT FORM =====
with col1:
    st.subheader("Enter Patient Data")
    with st.form("prediction_form"):
        inputs = []
        for cname in feature_names:
            pretty_name = prettify_label(cname)
            st.markdown(f"<div class='teal-label'>{pretty_name}</div>", unsafe_allow_html=True)
            raw = st.number_input(
                label="",
                min_value=float(X_min[cname]),
                max_value=float(X_max[cname]),
                value=float((X_min[cname] + X_max[cname]) / 2),
                step=0.01,
                format="%.5f",
                key=cname
            )
            scaled = (raw - X_min[cname]) / (X_max[cname] - X_min[cname])
            inputs.append(scaled)
        submitted = st.form_submit_button("🔍 Predict")

# ===== PREDICTION LOGIC =====
if submitted:
    x_sample = np.array(inputs).reshape(-1, 1)
    z = 1 / (1 + np.exp(-(np.dot(w.T, x_sample) + b)))
    prob = z[0][0]
    label = "Malignant" if prob > 0.5 else "Benign"

    with col2:
        st.subheader("Prediction Result")
        placeholder = st.empty()
        placeholder.info("⏳ Processing...")
        time.sleep(1.2)
        if label == "Malignant":
            placeholder.error(f"🚨 **{label} Tumor**")
        else:
            placeholder.success(f"🩺 **{label} Tumor**")

        # Confidence badge
        if prob >= 0.8:
            st.markdown(f"<span style='color:green;font-weight:bold'>High Confidence</span>", unsafe_allow_html=True)
        elif prob >= 0.6:
            st.markdown(f"<span style='color:orange;font-weight:bold'>Medium Confidence</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"<span style='color:red;font-weight:bold'>Low Confidence</span>", unsafe_allow_html=True)

        # Probability Gauge
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={'text': "Probability (%)", 'font': {'size': 20, 'color': text_color}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': accent_color},
                'steps': [
                    {'range': [0, 50], 'color': "#e0f7f9"},
                    {'range': [50, 100], 'color': "#caf0f8"}
                ],
            }
        ))
        gauge.update_layout(template=plotly_template)
        st.plotly_chart(gauge, use_container_width=True)

        # Feature Importance
        abs_weights = np.abs(w.flatten())
        importance_df = pd.DataFrame({
            'Feature': [prettify_label(f) for f in feature_names],
            'Importance': abs_weights
        }).sort_values(by="Importance", ascending=False)
        st.write("### Feature Importance")
        st.bar_chart(importance_df.set_index("Feature"))

# ===== EXPERT MODE: RANDOM SAMPLE TEST =====
with st.expander("🎯 Test on Real Sample from Dataset"):
    idx = st.number_input("Select Sample Index", 0, len(X_full)-1, step=1)
    sample = (X_full.iloc[idx] - X_min) / (X_max - X_min)
    x_sample = sample.values.reshape(-1, 1)
    z = 1 / (1 + np.exp(-(np.dot(w.T, x_sample) + b)))
    prob = z[0][0]
    pred_label = "Malignant" if prob > 0.5 else "Benign"
    actual_label = "Malignant" if y_full[idx] == 1 else "Benign"
    st.write(f"**Prediction:** {pred_label} ({prob*100:.2f}%)")
    st.write(f"**Actual:** {actual_label}")

# ===== BATCH PREDICTION =====
with st.expander("📂 Upload CSV for Batch Prediction"):
    uploaded_file = st.file_uploader("Upload CSV with same columns as dataset", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        for cname in feature_names:
            df[cname] = (df[cname] - X_min[cname]) / (X_max[cname] - X_min[cname])
        preds = 1 / (1 + np.exp(-(np.dot(w.T, df[feature_names].T) + b)))
        df["Prediction"] = np.where(preds.flatten() > 0.5, "Malignant", "Benign")
        st.dataframe(df)

# ===== ABOUT THE MODEL =====
with st.expander("ℹ️ About this Model"):
    st.markdown("""
    - **Algorithm:** Logistic Regression (custom NumPy implementation)  
    - **Dataset:** Breast Cancer Wisconsin (Diagnostic)  
    - **Normalization:** Min-Max scaling  
    - **Outputs:**  
        - 1 → Malignant  
        - 0 → Benign
    """)
