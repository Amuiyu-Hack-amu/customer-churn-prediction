import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from io import BytesIO

# ==================================
# Page Config
# ==================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🤖",
    layout="wide"
)

# ==========================================
# Sidebar  Project Information
# ==========================================

with st.sidebar:

    st.title("🤖 Customer Churn AI")

    st.markdown("---")

    st.success("### Project Information")

    st.write("**Model :** Random Forest")
    st.write("**Accuracy :** 78.93%")
    st.write("**Dataset :** Telco Customer Churn")
    st.write("**Records :** 7043")

    st.markdown("---")

    st.info("""
### Features

✅ Customer Churn Prediction

✅ Probability Score

✅ Interactive Dashboard

✅ Analytics Charts

✅ PDF Report Download
""")

    st.markdown("---")

    st.warning("Made with ❤️ using Python + Streamlit")

# ==================================
# Session State for Prediction History
# ==================================

if "history" not in st.session_state:
    st.session_state.history = pd.DataFrame(
        columns=[
            "Prediction",
            "Stay Probability (%)",
            "Churn Probability (%)"
        ]
    )

# ==================================
# Sidebar
# ==================================

st.sidebar.image(
    "https://streamlit.io/images/brand/streamlit-logo-primary-colormark-darktext.png",
    width=180
)

st.sidebar.title("📊 Dashboard Menu")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Prediction",
        "📈 Analytics",
        "ℹ About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("Random Forest Classifier")

st.sidebar.info("Accuracy : 78.93%")

# ==================================
# Load Model
# ==================================

model = joblib.load("models/churn_model.pkl")
features = joblib.load("models/features.pkl")
importance = joblib.load(
    "models/feature_importance.pkl"
)
# ==================================
# PDF Report Generator
# ==================================

def create_pdf_report(
        prediction,
        churn_probability,
        stay_probability
):

    buffer = BytesIO()

    pdf = canvas.Canvas(
        buffer,
        pagesize=letter
    )

    pdf.setFont(
        "Helvetica-Bold",
        18
    )

    pdf.drawString(
        50,
        750,
        "Customer Churn Prediction Report"
    )


    pdf.setFont(
        "Helvetica",
        12
    )

    y = 700


    pdf.drawString(
        50,
        y,
        f"Prediction: {prediction}"
    )

    y -= 40


    pdf.drawString(
        50,
        y,
        f"Churn Probability: {churn_probability:.2f}%"
    )


    y -= 40


    pdf.drawString(
        50,
        y,
        f"Stay Probability: {stay_probability:.2f}%"
    )


    y -= 40


    pdf.drawString(
        50,
        y,
        "Model: Random Forest Classifier"
    )


    y -= 40


    if churn_probability > 50:

        recommendation = (
            "Recommendation: "
            "Customer retention strategy required."
        )

    else:

        recommendation = (
            "Recommendation: "
            "Customer is safe."
        )


    pdf.drawString(
        50,
        y,
        recommendation
    )


    pdf.save()

    buffer.seek(0)

    return buffer

# ==================================
# Load Dataset
# ==================================

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# ======================================
# Theme Toggle
# ======================================

theme = st.sidebar.toggle("🌗🌙 Dark Mode", value=True)

if theme:
    bg = "#0F172A"
    card = "#1E293B"
    text = "#FFFFFF"
    subtitle = "#CBD5E1"
    border = "#334155"
else:
    bg = "#F8FAFC"
    card = "#FFFFFF"
    text = "#111827"
    subtitle = "#6B7280"
    border = "#E5E7EB"

sidebar = "#111827" if theme else "#E2E8F0"

# ==================================
# CSS
# ==================================

st.markdown(f"""
<style>

/* ===========================================
Background
=========================================== */

.stApp{{
    background:{bg};
    color:{text};
}}

/* ===========================================
Header
=========================================== */

.title{{
    font-size:50px;
    font-weight:900;
    text-align:center;

    background:linear-gradient(
        90deg,
        #38BDF8,
        #2563EB,
        #7C3AED
    );

    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;

    margin-bottom:5px;
}}

.subtitle{{
    text-align:center;
    color:{subtitle};
    font-size:18px;
    margin-bottom:30px;
}}

/* ===========================================
Cards
=========================================== */

[data-testid="stMetric"]{{

    background:{card};

    border-radius:20px;

    border:1px solid {border};

    padding:18px;

    box-shadow:0px 10px 25px rgba(0,0,0,.15);

}}

/* ===========================================
Button
=========================================== */

.stButton>button{{

    width:100%;

    height:58px;

    font-size:18px;

    font-weight:bold;

    color:white;

    border:none;

    border-radius:15px;

    background:linear-gradient(
        90deg,
        #2563EB,
        #06B6D4
    );

    transition:.3s;

}}

.stButton>button:hover{{

    transform:translateY(-2px);

    box-shadow:0px 10px 25px rgba(37,99,235,.40);

}}

/* ===========================================
Inputs
=========================================== */

.stSelectbox div[data-baseweb="select"]{{

    background:{card};

    border-radius:12px;

}}

.stNumberInput input{{

    background:{card};

}}

.stTextInput input{{

    background:{card};

}}

.stSlider{{

    padding-top:15px;

}}

/* ===========================================
Sidebar
=========================================== */

section[data-testid="stSidebar"]{{

    background:{sidebar};

}}

section[data-testid="stSidebar"] *{{

    color:{text};

}}

/* ===========================================
Dataframe
=========================================== */

[data-testid="stDataFrame"]{{

    border-radius:15px;

    overflow:hidden;

}}

/* ===========================================
Success Alert
=========================================== */

.stSuccess{{

    border-radius:15px;

}}

.stError{{

    border-radius:15px;

}}

.stInfo{{

    border-radius:15px;

}}

.stWarning{{

    border-radius:15px;

}}

/* ===========================================
Chart
=========================================== */

.js-plotly-plot{{

    border-radius:15px;

}}

/* ===========================================
Animation
=========================================== */

[data-testid="stMetric"]{{

    transition:.3s;

}}

[data-testid="stMetric"]:hover{{

    transform:translateY(-6px) scale(1.02);

    box-shadow:0px 20px 40px rgba(37,99,235,.35);

}}

/* ===========================================
Smooth Animation
=========================================== */

*{{
    transition:.25s ease;
}}

/* ===============================
Premium Metric Cards
=============================== */


/* premium lagenge */
[data-testid="stMetric"]{{

    background: rgba(255,255,255,0.08);

    backdrop-filter: blur(20px);

    -webkit-backdrop-filter: blur(20px);

    border:1px solid rgba(255,255,255,.18);

    border-radius:20px;

    padding:18px;

    text-align:center;

    box-shadow:0 8px 30px rgba(0,0,0,.18);

}}

[data-testid="stMetricValue"]{{

    font-size:32px;

    font-weight:800;

}}

[data-testid="stMetricLabel"]{{

    font-size:16px;

}}

</style>
""", unsafe_allow_html=True)

# ==================================
# Header
# ==================================

st.markdown("""
<h1 class='title'>
🤖 Customer Churn Prediction AI
</h1>

<p class='subtitle'>
Predict Customer Churn using Machine Learning (Random Forest)
</p>
""", unsafe_allow_html=True)

# ==================================
# Layout
# ==================================
if page == "🏠 Prediction":

    # Yahan tumhara pura prediction form rahega
    
    left,right = st.columns([2,1])

    # ==================================
    # LEFT
    # ==================================

    with left:

        st.subheader("👤 Customer Information")

        gender = st.selectbox(
            "Gender",
            ["Female","Male"]
        )

        senior = st.selectbox(
            "Senior Citizen",
            ["No","Yes"]
        )

        partner = st.selectbox(
            "Partner",
            ["No","Yes"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["No","Yes"]
        )

        phone = st.selectbox(
            "Phone Service",
            ["No","Yes"]
        )

        multiple = st.selectbox(
            "Multiple Lines",
            [
                "No",
                "Yes",
                "No phone service"
            ]
        )

        internet = st.selectbox(
            "Internet Service",
            [
                "DSL",
                "Fiber optic",
                "No"
            ]
        )

        security = st.selectbox(
            "Online Security",
            [
                "No",
                "Yes",
                "No internet service"
            ]
        )

        backup = st.selectbox(
            "Online Backup",
            [
                "No",
                "Yes",
                "No internet service"
            ]
        )

        device = st.selectbox(
            "Device Protection",
            [
                "No",
                "Yes",
                "No internet service"
            ]
        )

        support = st.selectbox(
            "Tech Support",
            [
                "No",
                "Yes",
                "No internet service"
            ]
        )

        tv = st.selectbox(
            "Streaming TV",
            [
                "No",
                "Yes",
                "No internet service"
            ]
        )

        movies = st.selectbox(
            "Streaming Movies",
            [
                "No",
                "Yes",
                "No internet service"
            ]
        )

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        paper = st.selectbox(
            "Paperless Billing",
            [
                "No",
                "Yes"
            ]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        tenure = st.slider(
            "Tenure",
            0,
            72,
            12
        )

        monthly = st.slider(
            "Monthly Charges",
            18.0,
            120.0,
            60.0
        )

        total = st.number_input(
            "Total Charges",
            value=500.0
        )

    # ==================================
    # RIGHT
    # ==================================

    with right:

        st.markdown("## 📊 Dashboard Overview")

        total_customers = len(df)
        churn_customers = df["Churn"].value_counts()["Yes"]
        stayed_customers = df["Churn"].value_counts()["No"]
        retention = (stayed_customers / total_customers) * 100

        c1, c2 = st.columns(2)

        with c1:
            st.metric("👥 Customers", f"{total_customers:,}")
            st.metric("❌ Churn", churn_customers)
            st.metric("🌳 Model", "Random Forest")

        with c2:
            st.metric("✅ Retained", stayed_customers)
            st.metric("📈 Accuracy", "78.93%")
            st.metric("💙 Retention", f"{retention:.1f}%")

    st.divider()

    predict = st.button(
        "🔮 Predict Customer Churn"
    )



    # ==================================
    # Prediction
    # ==================================

    if predict:
            # Spinner (Professional Loading)------------#
        with st.spinner("🔄 Predicting Customer Churn..."):

            # Empty dataframe with all required features
            input_df = pd.DataFrame(0, index=[0], columns=features)

            # Numeric Features
            input_df["SeniorCitizen"] = 1 if senior == "Yes" else 0
            input_df["tenure"] = tenure
            input_df["MonthlyCharges"] = monthly
            input_df["TotalCharges"] = total

            # Boolean Features
            input_df["gender_Male"] = (gender == "Male")
            input_df["Partner_Yes"] = (partner == "Yes")
            input_df["Dependents_Yes"] = (dependents == "Yes")
            input_df["PhoneService_Yes"] = (phone == "Yes")

            input_df["MultipleLines_No phone service"] = (
                multiple == "No phone service"
            )

            input_df["MultipleLines_Yes"] = (
                multiple == "Yes"
            )

            input_df["InternetService_Fiber optic"] = (
                internet == "Fiber optic"
            )

            input_df["InternetService_No"] = (
                internet == "No"
            )

            input_df["OnlineSecurity_No internet service"] = (
                security == "No internet service"
            )

            input_df["OnlineSecurity_Yes"] = (
                security == "Yes"
            )

            input_df["OnlineBackup_No internet service"] = (
                backup == "No internet service"
            )

            input_df["OnlineBackup_Yes"] = (
                backup == "Yes"
            )

            input_df["DeviceProtection_No internet service"] = (
                device == "No internet service"
            )

            input_df["DeviceProtection_Yes"] = (
                device == "Yes"
            )

            input_df["TechSupport_No internet service"] = (
                support == "No internet service"
            )

            input_df["TechSupport_Yes"] = (
                support == "Yes"
            )

            input_df["StreamingTV_No internet service"] = (
                tv == "No internet service"
            )

            input_df["StreamingTV_Yes"] = (
                tv == "Yes"
            )

            input_df["StreamingMovies_No internet service"] = (
                movies == "No internet service"
            )

            input_df["StreamingMovies_Yes"] = (
                movies == "Yes"
            )

            input_df["Contract_One year"] = (
                contract == "One year"
            )

            input_df["Contract_Two year"] = (
                contract == "Two year"
            )

            input_df["PaperlessBilling_Yes"] = (
                paper == "Yes"
            )

            input_df["PaymentMethod_Credit card (automatic)"] = (
                payment == "Credit card (automatic)"
            )

            input_df["PaymentMethod_Electronic check"] = (
                payment == "Electronic check"
            )

            input_df["PaymentMethod_Mailed check"] = (
                payment == "Mailed check"
            )

            # ---------------------------
            # Prediction
            # ---------------------------

            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0]

            churn_prob = probability[1] * 100
            stay_prob = probability[0] * 100

            # =====================================================
            # 🎯 Prediction Result
            # =====================================================

            st.divider()
            st.header("🎯 Prediction Result")

            if prediction == 1:
                result = "High Churn Risk"
                st.error("🔴 Customer is likely to Churn")
                st.snow()
            else:
                result = "Low Churn Risk"
                st.success("🟢 Customer is likely to Stay")
                st.balloons()

            st.toast("Prediction Completed Successfully ✅")
            st.success("AI Prediction Finished Successfully 🚀")

            # =====================================================
            # 🔥 AI Churn Risk Meter
            # =====================================================

            st.divider()
            st.subheader("🔥 AI Churn Risk Meter")

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=churn_prob,
                    title={"text": "Churn Probability (%)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "red"},
                        "steps": [
                            {"range": [0, 30], "color": "lightgreen"},
                            {"range": [30, 60], "color": "yellow"},
                            {"range": [60, 80], "color": "orange"},
                            {"range": [80, 100], "color": "red"},
                        ],
                    },
                )
            )

            st.plotly_chart(fig, width="stretch")

            if churn_prob < 30:
                st.success("🟢 Low Risk Customer")

            elif churn_prob < 60:
                st.warning("🟡 Medium Risk Customer")

            elif churn_prob < 80:
                st.warning("🟠 High Risk Customer")

            else:
                st.error("🔴 Critical Churn Risk Customer")

            # =====================================================
            # ❤️ Customer Health Score
            # =====================================================

            st.divider()

            score = int(100 - churn_prob)

            st.subheader("❤️ Customer Health Score")

            st.progress(score)

            st.metric(
                "Health Score",
                f"{score}/100"
            )

            # =====================================================
            # 🤖 AI Recommendation
            # =====================================================

            st.divider()

            st.subheader("🤖 AI Recommendation")

            if churn_prob >= 80:

                st.error("🚨 Immediate Action Required")

                st.markdown("""
            ### Recommended Actions

            ✅ Offer Special Discount

            ✅ Personal Customer Care Call

            ✅ Upgrade Contract Plan

            ✅ Free Premium Services

            ✅ Loyalty Rewards

            ✅ Priority Technical Support
            """)

            elif churn_prob >= 60:

                st.warning("⚠ High Risk Customer")

                st.markdown("""
            ### Recommended Actions

            ✅ Offer Discount Coupon

            ✅ Contact Customer

            ✅ Explain Premium Benefits

            ✅ Improve Customer Support
            """)

            elif churn_prob >= 30:

                st.info("🟡 Medium Risk Customer")

                st.markdown("""
            ### Suggested Actions

            ✅ Send Promotional Email

            ✅ Offer Better Internet Plan

            ✅ Reward Loyalty Points
            """)

            else:

                st.success("🟢 Healthy Customer")

                st.markdown("""
            ### Customer is Stable

            ✅ Keep Existing Service

            ✅ Send Thank You Email

            ✅ Loyalty Bonus

            ✅ Maintain Good Support
            """)

            # =====================================================
            # 📌 Business Decision
            # =====================================================

            st.divider()

            st.subheader("📌 Business Decision")

            if churn_prob >= 75:

                st.metric(
                    "Priority",
                    "HIGH 🔴"
                )

            elif churn_prob >= 50:

                st.metric(
                    "Priority",
                    "MEDIUM 🟡"
                )

            else:

                st.metric(
                    "Priority",
                    "LOW 🟢"
                )

            # =====================================================
            # 📊 Prediction Probability
            # =====================================================

            st.divider()

            st.subheader("📊 Prediction Probability")

            st.progress(int(max(stay_prob, churn_prob)))

            c1, c2 = st.columns(2)

            with c1:

                st.metric(
                    "🟢 Stay Probability",
                    f"{stay_prob:.2f}%"
                )

            with c2:

                st.metric(
                    "🔴 Churn Probability",
                    f"{churn_prob:.2f}%"
                )

            # =====================================================
            # 📋 Customer Summary
            # =====================================================

            st.divider()

            st.subheader("📋 Customer Summary")

            summary = pd.DataFrame({
                "Field": [
                    "Gender",
                    "Senior Citizen",
                    "Partner",
                    "Dependents",
                    "Tenure",
                    "Monthly Charges",
                    "Total Charges",
                    "Internet",
                    "Contract",
                    "Prediction"
                ],
                "Value": [
                    gender,
                    senior,
                    partner,
                    dependents,
                    tenure,
                    monthly,
                    total,
                    internet,
                    contract,
                    result
                ]
            })

            st.dataframe(
                summary,
                width="stretch",
                hide_index=True
            )

            # =====================================================
            # 💡 Business Insights
            # =====================================================

            st.divider()

            st.subheader("💡 Business Insights")

            tips = []

            if contract == "Month-to-month":
                tips.append("✔ Offer yearly contract discounts to improve retention.")

            if internet == "Fiber optic":
                tips.append("✔ Improve Fiber service quality and customer support.")

            if monthly > 80:
                tips.append("✔ High monthly charges may increase churn risk.")

            if tenure < 12:
                tips.append("✔ New customers benefit from onboarding and welcome offers.")

            if partner == "No":
                tips.append("✔ Family plans may increase long-term retention.")

            if len(tips) == 0:

                st.success("🎉 No major churn indicators detected.")

            else:

                for tip in tips:
                    st.info(tip)

# <----------------------------------------------------------------------->
            # ===============================
            # Download PDF Report
            # ===============================

            if prediction == 1:

                result = "High Churn Risk"

            else:

                result = "Low Churn Risk"

            # PDF Report
            pdf_file = create_pdf_report(
                result,
                churn_prob,
                stay_prob
            )


            st.download_button(

                label="📄 Download Prediction Report",

                data=pdf_file,

                file_name="customer_churn_report.pdf",

                mime="application/pdf"

            )

            # ==================================
            # Save Prediction in History
            # ==================================

            new_row = pd.DataFrame({
                "Prediction": [result],
                "Stay Probability (%)": [round(stay_prob, 2)],
                "Churn Probability (%)": [round(churn_prob, 2)]
            })

            # ==================================
            # Save History Permanently (CSV)
            # ==================================

            import os

            if os.path.exists("prediction_history.csv"):

                old = pd.read_csv("prediction_history.csv")

                all_history = pd.concat(
                    [old, new_row],
                    ignore_index=True
                )

            else:

                all_history = new_row

            all_history.to_csv(
                "prediction_history.csv",
                index=False
            )
# <--------------------------------------------->
            st.session_state.history = all_history

            # <--------->

            st.subheader("📜 Prediction History")

            st.dataframe(
                st.session_state.history,
                width="stretch"
            )

            # ==================================
            # Download CSV
            # ==================================

            csv = st.session_state.history.to_csv(index=False)

            st.download_button(
                "📥 Download Prediction History",
                data=csv,
                file_name="prediction_history.csv",
                mime="text/csv",
                width="stretch"
            )

            # ==================================
            # Clear History
            # ==================================

            if st.button("🗑 Clear History", width="stretch"):

                st.session_state.history = pd.DataFrame(
                    columns=[
                        "Prediction",
                        "Stay Probability (%)",
                        "Churn Probability (%)"
                    ]
                )

                if os.path.exists("prediction_history.csv"):
                    os.remove("prediction_history.csv")

                st.success("Prediction History Cleared")


# ==================================
# Analytics Dashboard  new wala live chart
# ==================================

if page == "📈 Analytics":

    st.title("📈 Analytics Dashboard")

    # Refresh Button
    if st.button("🔄 Refresh Dashboard"):
        st.rerun()

    st.divider()

    # ==============================
    # Feature Importance
    # ==============================

    st.subheader("🔥 Top 10 Important Features")

    top_features = importance.sort_values(
        by="Importance",
        ascending=False
    ).head(10)

    fig = px.bar(
        top_features,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        title="Top Features Affecting Churn"
    )

    fig.update_layout(height=500)

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    # ==============================
    # Two Column Layout
    # ==============================

    col1, col2 = st.columns(2)

    with col1:

        # -----------------------

        st.subheader("📊 Churn Distribution")

        fig = px.bar(
            x=df["Churn"].value_counts().index,
            y=df["Churn"].value_counts().values,
            color=df["Churn"].value_counts().index,
            text=df["Churn"].value_counts().values,
            title="Customer Churn"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        # -----------------------

        st.subheader("📑 Contract Types")

        fig = px.bar(
            x=df["Contract"].value_counts().index,
            y=df["Contract"].value_counts().values,
            color=df["Contract"].value_counts().index,
            title="Contract Distribution"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        # -----------------------

        st.subheader("💳 Payment Methods")

        fig = px.bar(
            x=df["PaymentMethod"].value_counts().index,
            y=df["PaymentMethod"].value_counts().values,
            color=df["PaymentMethod"].value_counts().index,
            title="Payment Methods"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with col2:

        # -----------------------

        st.subheader("🌐 Internet Services")

        fig = px.pie(
            names=df["InternetService"].value_counts().index,
            values=df["InternetService"].value_counts().values,
            hole=0.55,
            title="Internet Service"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        # -----------------------

        st.subheader("💰 Monthly Charges")

        fig = px.histogram(
            df,
            x="MonthlyCharges",
            nbins=35,
            title="Monthly Charges Distribution"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        # -----------------------

        st.subheader("🥧 Customer Ratio")

        fig = px.pie(
            df,
            names="Churn",
            hole=0.60,
            title="Customer Churn Ratio"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # ==============================
    # Live Statistics
    # ==============================

    st.subheader("📌 Live Dataset Statistics")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Customers",
            len(df)
        )

    with c2:
        st.metric(
            "Churn",
            df["Churn"].value_counts()["Yes"]
        )

    with c3:
        st.metric(
            "Stayed",
            df["Churn"].value_counts()["No"]
        )

    with c4:
        st.metric(
            "Retention",
            f"{(df['Churn'].value_counts()['No']/len(df))*100:.1f}%"
        )

    st.divider()

    st.caption(
        "🚀 Customer Churn Prediction System | Python • Scikit-Learn • Streamlit • Plotly"
    )


# ==================================
# About Page
# ==================================

if page == "ℹ About Project":

    st.title("🤖 Customer Churn Prediction")

    st.markdown("""

## Project Details

Machine Learning Model

- Random Forest Classifier

Dataset

- Telco Customer Churn Dataset

Technology

- Python
- Pandas
- NumPy
- Scikit-Learn
- Plotly
- Streamlit

Features

✅ Prediction

✅ Dashboard

✅ AI Risk Meter

✅ Feature Importance

✅ PDF Report

✅ Business Recommendation

""")
    
# ==========================
# Professional Footer
# ==========================

st.markdown("---")

st.markdown(
"""
<div style='text-align:center;color:gray;'>

© 2026 Customer Churn Prediction System

Made with ❤️ using Python, Scikit-Learn & Streamlit

</div>
""",
unsafe_allow_html=True
)