import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Bank Customer Churn Predictor", page_icon="🏦", layout="wide")

@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load("churn_preprocessor.joblib")
    model = joblib.load("gb_churn_model.joblib")
    try:
        with open("churn_threshold.txt", "r") as f:
            default_thresh = float(f.read().strip())
    except FileNotFoundError:
        default_thresh = 0.2433
    return preprocessor, model, default_thresh

def engineer_features(df_in):
    d = df_in.copy()
    d["BalanceSalaryRatio"] = d["Balance"] / (d["EstimatedSalary"] + 1.0)
    d["TenureByAge"] = d["Tenure"] / (d["Age"] + 1e-5)
    d["IsZeroBalance"] = (d["Balance"] == 0).astype(int)
    return d

preprocessor, model, DEFAULT_THRESHOLD = load_artifacts()

# Sidebar
with st.sidebar:
    st.header("About the Model")
    st.write("**Algorithm:** Gradient Boosting Classifier")
    st.write("**Dataset:** Bank Customer Churn (10,000 customers, 20.37% churn)")
    st.divider()
    st.metric("ROC-AUC", "0.8716")
    st.metric("PR-AUC", "0.7237")
    st.metric("Churn Recall @ 0.24", "73.46%")
    st.metric("Churn Precision @ 0.24", "57.28%")
    st.metric("Churn F1 @ 0.24", "0.6437")
    st.divider()
    threshold = st.slider(
        "Churn Alert Threshold",
        min_value=0.05, max_value=0.90,
        value=round(DEFAULT_THRESHOLD, 2), step=0.01,
        help="Lower threshold = catch more churners (higher recall). Higher = fewer false alarms (higher precision)."
    )
    st.caption(f"Tuned F1-optimal threshold: `{DEFAULT_THRESHOLD:.4f}`")
    st.caption("CodSoft ML Internship — Task 3")

st.title("Bank Customer Churn Prediction System")
st.write("Predict whether a bank customer is likely to leave, explore the precision/recall trade-off live, or score a CSV batch.")

tab_single, tab_batch, tab_eval = st.tabs([
    "Single Customer Check",
    "Batch CSV Scoring",
    "Model Evaluation & Insights"
])

# ---------------- TAB 1: SINGLE CUSTOMER ----------------
with tab_single:
    st.caption("Quick test profiles:")
    sc_cols = st.columns(3)

    if "cust" not in st.session_state:
        st.session_state.cust = {
            "CreditScore": 650, "Geography": "France", "Gender": "Male",
            "Age": 34, "Tenure": 5, "Balance": 0.0,
            "NumOfProducts": 2, "HasCrCard": 1, "IsActiveMember": 1,
            "EstimatedSalary": 75000.0
        }

    if sc_cols[0].button("Loyal Active Customer", use_container_width=True):
        st.session_state.cust.update({
            "CreditScore": 740, "Geography": "France", "Gender": "Male",
            "Age": 31, "Tenure": 7, "Balance": 65000.0,
            "NumOfProducts": 2, "HasCrCard": 1, "IsActiveMember": 1,
            "EstimatedSalary": 85000.0
        })
    if sc_cols[1].button("High-Risk Inactive (Germany)", use_container_width=True):
        st.session_state.cust.update({
            "CreditScore": 520, "Geography": "Germany", "Gender": "Female",
            "Age": 52, "Tenure": 2, "Balance": 135000.0,
            "NumOfProducts": 1, "HasCrCard": 0, "IsActiveMember": 0,
            "EstimatedSalary": 60000.0
        })
    if sc_cols[2].button("Multi-Product Churn Risk", use_container_width=True):
        st.session_state.cust.update({
            "CreditScore": 600, "Geography": "Germany", "Gender": "Female",
            "Age": 48, "Tenure": 3, "Balance": 110000.0,
            "NumOfProducts": 3, "HasCrCard": 1, "IsActiveMember": 0,
            "EstimatedSalary": 95000.0
        })

    c = st.session_state.cust
    col1, col2, col3 = st.columns(3)

    with col1:
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"], index=["France", "Germany", "Spain"].index(c["Geography"]))
        gender = st.selectbox("Gender", ["Female", "Male"], index=0 if c["Gender"] == "Female" else 1)
        age = st.number_input("Age", min_value=18, max_value=95, value=int(c["Age"]))
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=int(c["CreditScore"]))

    with col2:
        tenure = st.slider("Tenure (Years)", 0, 10, int(c["Tenure"]))
        num_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=[1, 2, 3, 4].index(int(c["NumOfProducts"])))
        has_crcard = st.selectbox("Has Credit Card?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No", index=0 if c["HasCrCard"] == 1 else 1)
        is_active = st.selectbox("Is Active Member?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No", index=0 if c["IsActiveMember"] == 1 else 1)

    with col3:
        balance = st.number_input("Account Balance ($)", min_value=0.0, max_value=300000.0, value=float(c["Balance"]), step=1000.0)
        salary = st.number_input("Estimated Salary ($)", min_value=100.0, max_value=250000.0, value=float(c["EstimatedSalary"]), step=1000.0)

    if st.button("Predict Churn Risk", type="primary"):
        raw = pd.DataFrame([{
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
            "HasCrCard": has_crcard,
            "IsActiveMember": is_active,
            "EstimatedSalary": salary,
        }])

        eng = engineer_features(raw)
        eng = eng[list(preprocessor.feature_names_in_)]
        X_proc = preprocessor.transform(eng)
        prob = float(model.predict_proba(X_proc)[0, 1])
        will_churn = prob >= threshold

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Churn Probability", f"{prob * 100:.2f}%")
        m2.metric("Active Threshold", f"{threshold * 100:.0f}%")
        m3.metric("Prediction", "AT RISK (CHURN)" if will_churn else "LIKELY TO STAY")

        st.progress(min(max(prob, 0.0), 1.0))

        if will_churn:
            st.error(f"**Retention Alert:** Churn probability ({prob:.3f}) meets or exceeds your threshold ({threshold:.2f}). Consider proactive outreach or a targeted offer.")
        else:
            st.success(f"**Low Risk:** Churn probability ({prob:.3f}) is below your threshold ({threshold:.2f}).")

        signals = []
        if age >= 45:
            signals.append(f"Older age bracket (`{age}` yrs)")
        if geography == "Germany":
            signals.append("High-churn region (`Germany`: 32.4% baseline churn vs. ~16% in France/Spain)")
        if is_active == 0:
            signals.append("Inactive member (`26.9%` baseline churn vs. `14.3%` active)")
        if num_products >= 3:
            signals.append(f"High product count (`{num_products}` products — often associated with higher attrition)")

        if signals:
            st.markdown("#### Key Churn Signals Present")
            for s in signals:
                st.write(f"- {s}")

# ---------------- TAB 2: BATCH CSV SCORING ----------------
with tab_batch:
    st.write("Upload a CSV with raw customer columns (matching `Churn_Modelling.csv`) to score customers in bulk.")

    sample_customers = pd.DataFrame([
        {"CreditScore": 740, "Geography": "France", "Gender": "Male", "Age": 31, "Tenure": 7, "Balance": 65000.0, "NumOfProducts": 2, "HasCrCard": 1, "IsActiveMember": 1, "EstimatedSalary": 85000.0},
        {"CreditScore": 520, "Geography": "Germany", "Gender": "Female", "Age": 52, "Tenure": 2, "Balance": 135000.0, "NumOfProducts": 1, "HasCrCard": 0, "IsActiveMember": 0, "EstimatedSalary": 60000.0},
        {"CreditScore": 600, "Geography": "Germany", "Gender": "Female", "Age": 48, "Tenure": 3, "Balance": 110000.0, "NumOfProducts": 3, "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 95000.0},
        {"CreditScore": 680, "Geography": "Spain", "Gender": "Male", "Age": 29, "Tenure": 6, "Balance": 0.0, "NumOfProducts": 2, "HasCrCard": 1, "IsActiveMember": 1, "EstimatedSalary": 72000.0},
    ])
    st.download_button(
        "Download Sample CSV (try uploading this!)",
        data=sample_customers.to_csv(index=False).encode("utf-8"),
        file_name="sample_customers.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        base_cols = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
        missing = [col for col in base_cols if col not in df_in.columns]

        if missing:
            st.error(f"Missing required columns: `{missing}`")
        else:
            df_eng = engineer_features(df_in)
            X_batch = preprocessor.transform(df_eng[list(preprocessor.feature_names_in_)])
            probs = model.predict_proba(X_batch)[:, 1]

            df_out = df_in.copy()
            df_out["churn_probability"] = np.round(probs, 4)
            df_out["at_risk"] = (probs >= threshold).astype(int)

            at_risk_df = df_out[df_out["at_risk"] == 1].sort_values("churn_probability", ascending=False)
            k1, k2, k3 = st.columns(3)
            k1.metric("Customers Scored", f"{len(df_out):,}")
            k2.metric("At-Risk Customers", f"{len(at_risk_df):,}")
            k3.metric("Predicted Churn Rate", f"{(len(at_risk_df) / len(df_out)) * 100:.1f}%")

            st.markdown("#### At-Risk Customers (Highest Probability First)")
            st.dataframe(at_risk_df.head(50), use_container_width=True)

            st.download_button(
                "Download At-Risk Customers CSV",
                data=at_risk_df.to_csv(index=False).encode("utf-8"),
                file_name="at_risk_customers.csv",
                mime="text/csv",
            )

# ---------------- TAB 3: MODEL EVALUATION & INSIGHTS ----------------
with tab_eval:
    st.subheader("Model Performance & Feature Importance")
    comp_df = pd.DataFrame([
        {"Model": "Logistic Regression (baseline)", "Accuracy": 0.8060, "Precision": 0.5714, "Recall": 0.1867, "F1": 0.2815, "ROC-AUC": 0.7728, "PR-AUC": 0.4761},
        {"Model": "Logistic Regression (balanced)", "Accuracy": 0.7120, "Precision": 0.3872, "Recall": 0.7125, "F1": 0.5017, "ROC-AUC": 0.7751, "PR-AUC": 0.4665},
        {"Model": "Random Forest (balanced)", "Accuracy": 0.8315, "Precision": 0.5723, "Recall": 0.6806, "F1": 0.6218, "ROC-AUC": 0.8614, "PR-AUC": 0.6960},
        {"Model": "Gradient Boosting (threshold=0.50)", "Accuracy": 0.8690, "Precision": 0.7984, "Recall": 0.4767, "F1": 0.5969, "ROC-AUC": 0.8716, "PR-AUC": 0.7237},
        {"Model": "Gradient Boosting (tuned=0.2433)", "Accuracy": 0.8345, "Precision": 0.5728, "Recall": 0.7346, "F1": 0.6437, "ROC-AUC": 0.8716, "PR-AUC": 0.7237},
    ])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("#### Top 10 Predictive Features")
    feat_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_
    fi_df = pd.DataFrame({"Feature": feat_names, "Importance": importances})
    fi_df = fi_df.sort_values("Importance", ascending=False).head(10).set_index("Feature")
    st.bar_chart(fi_df)

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.image("confusion_matrix_churn.png", caption="Confusion Matrix (threshold = 0.2433)", use_container_width=True)
    with col_p2:
        st.image("pr_curve_churn.png", caption="Precision-Recall Curve (PR-AUC = 0.7237)", use_container_width=True)