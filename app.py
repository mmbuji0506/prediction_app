import numpy as np
import joblib
import streamlit as st

# ----Page settings -----
st.set_page_config(page_title="Household Poverty Predictor", page_icon="🏠", layout="centered")


# --Load the model and preprocessing tools (only once, then reused) ------
@st.cache_resource
def load_tools():
    lr = joblib.load("lrmodel.pkl")            # trained Logistic Regression model
    scaler = joblib.load("scaler.pkl")         # scales hh_size and land_acres
    encoder = joblib.load("educ_encoder.pkl")  # turns head_educ text into a number
    return lr, scaler, encoder


try:
    lr, scaler, encoder = load_tools()
except FileNotFoundError as e:
    st.error(f"Could not find a model file: {e.filename}. "
             "Put lrmodel.pkl, scaler.pkl and educ_encoder.pkl in the same folder as app.py.")
    st.stop()


# ---------- Title ----------
st.title("🏠 Household Poverty Predictor")
st.write("Enter the household's details below and click **Predict** to see whether "
         "the model classifies it as **poor** or **not poor**.")


# ---------- Input form ----------
with st.form("household_form"):
    col1, col2 = st.columns(2)

    with col1:
        area = st.radio("Area of residence", ["Rural", "Urban"], horizontal=True)
        hh_size = st.number_input("Household size (number of people)",
                                  min_value=1, max_value=30, value=5, step=1)

    with col2:
        head_educ = st.selectbox("Education of household head",
                                 list(encoder.categories_[0]))   # No schooling, Primary, Secondary, Tertiary
        land_acres = st.number_input("Land owned (acres)",
                                     min_value=0.0, max_value=300.0, value=1.0, step=0.1)

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)


# ---------- Prediction (same preprocessing as in the notebook) ----------
if submitted:
    urban = 1 if area == "Urban" else 0                       # 1 = urban, 0 = rural
    educ_code = encoder.transform([[head_educ]])[0, 0]        # e.g. 'Primary' -> 1.0

    # Same column order as training: [urban, hh_size, head_educ, land_acres]
    x = np.array([[urban, hh_size, educ_code, land_acres]], dtype=float)
    x[:, [1, 3]] = scaler.transform(x[:, [1, 3]])         # scale hh_size and land_acres

    is_poor = lr.predict(x)[0] == 1
    chance_poor = lr.predict_proba(x)[0, 1]

    st.divider()
    if is_poor:
        st.error(f"### 🔴 POOR household\nChance of being poor: **{chance_poor:.0%}**")
    else:
        st.success(f"### 🟢 NOT POOR household\nChance of being poor: **{chance_poor:.0%}**")

    st.progress(float(chance_poor), text=f"Probability of being poor: {chance_poor:.1%}")


