import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from groq import Groq
from IPython.display import Image
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dyslexia Risk Screening",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
    <style>
    .main { background-color: #F0FDFA; }
    .stButton>button {
        background-color: #0D9488;
        color: white;
        border-radius: 8px;
        padding: 0.5em 2em;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover { background-color: #0A1628; }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin: 20px 0;
    }
    .risk { background-color: #FEE2E2; color: #991B1B; }
    .safe { background-color: #D1FAE5; color: #065F46; }
    </style>
""", unsafe_allow_html=True)

# ── Load model files ─────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    model         = joblib.load("models/xgboost_dyslexia.pkl")
    scaler        = joblib.load("models/scaler.pkl")
    threshold     = joblib.load("models/best_threshold.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    return model, scaler, threshold, feature_names

model, scaler, threshold, feature_names = load_models()

# ── Groq client ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_groq():
    return Groq(api_key=st.secrets["GROQ_API_KEY"])

client = load_groq()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/brain.png", width=80)
    st.title("🧠 Dyslexia Screening")
    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠 Home",
        "🔍 Predict",
        "📊 SHAP Explanation",
        "🤖 AI Assistant"
    ])
    st.markdown("---")
    st.caption("CSE 445 — Machine Learning")
    st.caption("North South University")



    # ── HOME PAGE ─────────────────────────────────────────────────────────────────
if page == "🏠 Home":
    st.title("🧠 Early Detection of Dyslexia in Children")
    st.markdown("#### A Machine Learning Approach Using Gamified Cognitive Testing")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Dataset Size", "3,644 children")
        st.metric("Age Range", "7 - 17 years")
    with col2:
        st.metric("Best Model", "XGBoost")
        st.metric("AUC-ROC", "0.8715")
    with col3:
        st.metric("F1 Score", "0.5399")
        st.metric("Features Used", "196 game metrics")

    st.markdown("---")
    st.markdown("### How It Works")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.info("**Step 1**\n\nUpload child's game score CSV file")
    with col2:
        st.info("**Step 2**\n\nXGBoost model predicts dyslexia risk")
    with col3:
        st.info("**Step 3**\n\nSHAP explains which features drove the prediction")
    with col4:
        st.info("**Step 4**\n\nAI assistant generates clinician report & answers questions")

    st.markdown("---")
    st.markdown("### About the Model")
    st.markdown("""
    - **Dataset:** Gamified cognitive test data (Kaggle) — 32 mini-games × 6 metrics each
    - **Model:** XGBoost with threshold=0.25, trained on SMOTE-balanced data
    - **Key predictors:** Age, Native Language, Clicks28, Clicks24, Clicks25, Missrate31, Accuracy13
    - **Novelty:** Raw per-game features outperform engineered aggregates across all 4 models
    """)

    st.warning("⚠️ This tool is for screening purposes only and does not replace professional clinical diagnosis.")




    # ── PREDICT PAGE ──────────────────────────────────────────────────────────────
elif page == "🔍 Predict":
    st.title("🔍 Dyslexia Risk Prediction")
    st.markdown("Upload a CSV file containing a child's game scores to predict dyslexia risk.")
    st.markdown("---")

    
     # Input mode selector
    input_mode = st.radio("Choose input method:", 
                        ["📁 Upload CSV", "✏️ Manual Input"],
                        horizontal=True)

    st.markdown("---")

    # ── UPLOAD CSV MODE ───────────────────────────────────────────────────────────
    if input_mode == "📁 Upload CSV":
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

        if uploaded_file is not None:
            try:
                df_input = pd.read_csv(uploaded_file)
                st.success(f"File loaded: {df_input.shape[0]} row(s), {df_input.shape[1]} column(s)")
                st.dataframe(df_input.head())

                missing_cols = [c for c in feature_names if c not in df_input.columns]
                if missing_cols:
                    st.error(f"Missing columns: {missing_cols[:5]}... Please upload correct format.")
                else:
                    df_input = df_input[feature_names]
                    scaled   = scaler.transform(df_input)
                    probs    = model.predict_proba(scaled)[:, 1]
                    preds    = (probs >= threshold).astype(int)

                    st.markdown("---")
                    st.markdown("### Prediction Results")

                    results_df = pd.DataFrame({
                        "Child #":     range(1, len(preds) + 1),
                        "Probability": probs.round(4),
                        "Risk Level":  ["🔴 Dyslexia Risk" if p == 1 else "🟢 No Risk" for p in preds],
                    })
                    st.dataframe(results_df, use_container_width=True)

                    n_risk = sum(preds)
                    n_safe = len(preds) - n_risk
                    col1, col2 = st.columns(2)
                    with col1:
                        st.error(f"🔴 At Risk: {n_risk} child(ren)")
                    with col2:
                        st.success(f"🟢 No Risk: {n_safe} child(ren)")

                    st.session_state["scaled"]   = scaled
                    st.session_state["probs"]    = probs
                    st.session_state["preds"]    = preds
                    st.session_state["df_input"] = df_input

            except Exception as e:
                st.error(f"Error: {e}")
        else:
            st.info("👆 Upload a CSV file to get started. You can use `data/test_samples.csv` for testing.")

    # ── MANUAL INPUT MODE ─────────────────────────────────────────────────────────
    elif input_mode == "✏️ Manual Input":
        st.markdown("### Enter Child's Information")
        st.info("Enter key features below — remaining features will be filled with dataset averages automatically.")

        # Load dataset averages
        @st.cache_data
        def load_averages():
            df_raw = pd.read_csv("data/dyslexia_raw.csv", sep=';')
            df_raw['Gender']     = df_raw['Gender'].map({'Male': 0, 'Female': 1})
            df_raw['Nativelang'] = df_raw['Nativelang'].map({'No': 0, 'Yes': 1})
            df_raw['Otherlang']  = df_raw['Otherlang'].map({'No': 0, 'Yes': 1})
            df_raw['Dyslexia']   = df_raw['Dyslexia'].map({'No': 0, 'Yes': 1})
            return df_raw[feature_names].mean()

        averages = load_averages()

        # Manual inputs for key features only
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Demographics")
            age        = st.number_input("Age (years)", min_value=7, max_value=17, value=10)
            gender     = st.selectbox("Gender", ["Male", "Female"])
            nativelang = st.selectbox("Native Spanish Speaker?", ["No", "Yes"])
            otherlang  = st.selectbox("Knows Other Language?", ["No", "Yes"])

        with col2:
            st.markdown("#### Key Game Metrics (Top SHAP Features)")
            clicks28   = st.slider("Clicks — Game 28",  min_value=0, max_value=50, value=10)
            clicks24   = st.slider("Clicks — Game 24",  min_value=0, max_value=50, value=10)
            clicks25   = st.slider("Clicks — Game 25",  min_value=0, max_value=50, value=10)
            missrate31 = st.slider("Miss Rate — Game 31", min_value=0.0, max_value=1.0, value=0.3, step=0.01)
            accuracy13 = st.slider("Accuracy — Game 13", min_value=0.0, max_value=1.0, value=0.6, step=0.01)
            
            
            
            # clicks28   = st.slider("Clicks — Game 28",  min_value=0, max_value=158, value=8)   # mean=8
            # clicks24   = st.slider("Clicks — Game 24",  min_value=0, max_value=92,  value=5)   # mean=5
            # clicks25   = st.slider("Clicks — Game 25",  min_value=0, max_value=146, value=6)   # mean=6
            # missrate31 = st.slider("Miss Rate — Game 31", min_value=0.0, max_value=1.0, value=0.0, step=0.01)  # median=0.0
            # accuracy13 = st.slider("Accuracy — Game 13", min_value=0.0, max_value=1.0, value=1.0, step=0.01)  # median=1.0

        if st.button("🔍 Predict", key="manual_predict"):
            # Start with dataset averages for all features
            input_data = averages.copy()

            # Override with manual inputs
            input_data["Age"]        = age
            input_data["Gender"]     = 0 if gender == "Male" else 1
            input_data["Nativelang"] = 1 if nativelang == "Yes" else 0
            input_data["Otherlang"]  = 1 if otherlang == "Yes" else 0
            input_data["Clicks28"]   = clicks28
            input_data["Clicks24"]   = clicks24
            input_data["Clicks25"]   = clicks25
            input_data["Missrate31"] = missrate31
            input_data["Accuracy13"] = accuracy13

            # Predict
            df_input   = pd.DataFrame([input_data])
            scaled     = scaler.transform(df_input)
            prob       = model.predict_proba(scaled)[:, 1][0]
            pred       = 1 if prob >= threshold else 0

            st.markdown("---")
            st.markdown("### Prediction Result")

            if pred == 1:
                st.markdown('<div class="result-box risk">🔴 Dyslexia Risk Detected</div>', 
                        unsafe_allow_html=True)
            else:
                st.markdown('<div class="result-box safe">🟢 No Dyslexia Risk Detected</div>', 
                        unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Probability", f"{prob:.4f}")
            with col2:
                st.metric("Threshold", f"{threshold}")
            with col3:
                st.metric("Risk", "High 🔴" if pred == 1 else "Low 🟢")

            # Store for SHAP and LLM pages
            st.session_state["scaled"]   = scaled
            st.session_state["probs"]    = np.array([prob])
            st.session_state["preds"]    = np.array([pred])
            st.session_state["df_input"] = df_input
            st.warning("""
                    ⚠️ Manual input mode sets 187 features to dataset averages automatically.
                    Only use this for demonstration purposes.
                    For accurate clinical predictions, use CSV Upload with complete game data.
                    """)


        # ── SHAP EXPLANATION PAGE ─────────────────────────────────────────────────────
elif page == "📊 SHAP Explanation":
    st.title("📊 SHAP Explanation")
    st.markdown("Understand which features drove the prediction for each child.")
    st.markdown("---")

    if "scaled" not in st.session_state:
        st.warning("⚠️ Please upload a CSV file on the Predict page first.")
    else:
        scaled   = st.session_state["scaled"]
        probs    = st.session_state["probs"]
        preds    = st.session_state["preds"]
        df_input = st.session_state["df_input"]

        # Child selector
        child_idx = st.selectbox(
            "Select child to explain:",
            options=range(len(preds)),
            format_func=lambda x: f"Child {x+1} — {'🔴 At Risk' if preds[x] == 1 else '🟢 No Risk'} (prob={probs[x]:.3f})"
        )

        st.markdown(f"### Child {child_idx + 1} Prediction")
        if preds[child_idx] == 1:
            st.markdown('<div class="result-box risk">🔴 Dyslexia Risk Detected</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-box safe">🟢 No Dyslexia Risk Detected</div>', unsafe_allow_html=True)

        st.metric("Predicted Probability", f"{probs[child_idx]:.4f}")
        st.metric("Threshold", f"{threshold}")

        # SHAP values
        with st.spinner("Calculating SHAP values..."):
            explainer  = shap.TreeExplainer(model)
            shap_vals  = explainer.shap_values(
                pd.DataFrame(scaled, columns=feature_names)
            )
            child_shap = shap_vals[child_idx]

        # Top features table
        st.markdown("### Top 10 Contributing Features")
        shap_df = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Value": child_shap,
            "Impact": ["Increases Risk" if v > 0 else "Decreases Risk" for v in child_shap]
        }).reindex(pd.Series(child_shap).abs().sort_values(ascending=False).index)
        st.dataframe(shap_df.head(10), use_container_width=True)

        # SHAP bar plot for this child
        st.markdown("### SHAP Feature Importance Plot")
        with st.spinner("Generating plot..."):
            fig, ax = plt.subplots(figsize=(10, 6))
            top10_idx  = pd.Series(child_shap).abs().nlargest(10).index
            top10_vals = [child_shap[i] for i in top10_idx]
            top10_names = [feature_names[i] for i in top10_idx]
            colors = ["#EF4444" if v > 0 else "#0D9488" for v in top10_vals]
            ax.barh(top10_names[::-1], top10_vals[::-1], color=colors[::-1])
            ax.axvline(x=0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP Value")
            ax.set_title(f"Child {child_idx+1} — Top 10 Features Driving Prediction")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Store shap info for LLM page
        st.session_state["child_idx"]  = child_idx
        st.session_state["child_shap"] = child_shap
        st.session_state["shap_df"]    = shap_df





        # ── AI ASSISTANT PAGE ─────────────────────────────────────────────────────────
elif page == "🤖 AI Assistant":
    st.title("🤖 AI Assistant")
    st.markdown("Get AI-generated explanations, clinician reports, and ask questions.")
    st.markdown("---")

    if "preds" not in st.session_state:
        st.warning("⚠️ Please upload a CSV and run prediction first.")
    else:
        preds    = st.session_state["preds"]
        probs    = st.session_state["probs"]
        child_idx = st.session_state.get("child_idx", 0)
        shap_df  = st.session_state.get("shap_df", None)

        # Child selector
        child_idx = st.selectbox(
            "Select child:",
            options=range(len(preds)),
            format_func=lambda x: f"Child {x+1} — {'🔴 At Risk' if preds[x] == 1 else '🟢 No Risk'} (prob={probs[x]:.3f})",
            index=child_idx
        )

        prob      = probs[child_idx]
        pred      = preds[child_idx]
        risk_text = "at risk of dyslexia" if pred == 1 else "not at risk of dyslexia"

        # Get top SHAP features for this child
        if shap_df is not None:
            top5_features = shap_df.head(5)[["Feature", "SHAP Value", "Impact"]].to_string(index=False)
        else:
            top5_features = "SHAP values not available — please visit SHAP page first."

        st.markdown("---")

        # ── TAB 1: Natural Language Explanation ──────────────────────────────
        tab1, tab2, tab3 = st.tabs([
            "📝 Prediction Explanation",
            "📋 Clinician Report",
            "💬 Chatbot"
        ])

        with tab1:
            st.markdown("### Natural Language Explanation")
            if st.button("Generate Explanation", key="explain_btn"):
                with st.spinner("Generating explanation..."):
                    prompt = f"""
You are an educational psychologist assistant helping teachers and parents understand dyslexia screening results.

A child (Child {child_idx + 1}) was screened using a gamified cognitive test. The machine learning model predicted they are {risk_text} with a probability of {prob:.2%}.

Top 5 features that influenced this prediction:
{top5_features}

"Write a clear, compassionate, non-technical explanation (2 short paragraphs)" of:
1. What the prediction means
2. Which cognitive areas showed the most significant patterns
3. What the next steps should be for parents and teachers
4. A reassuring closing note

Do not use technical ML terms. Write as if speaking directly to a concerned parent.
"""
                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=200
                    )
                    explanation = response.choices[0].message.content
                    st.markdown(explanation)
                    st.session_state["explanation"] = explanation

        # ── TAB 2: Clinician Report ───────────────────────────────────────────
        with tab2:
            st.markdown("### Clinician Report")
            if st.button("Generate Report", key="report_btn"):
                with st.spinner("Generating clinician report..."):
                    prompt = f"""
You are a clinical psychologist writing a brief screening report for a pediatric specialist.

Patient: Child {child_idx + 1}
Screening Tool: Gamified Cognitive Assessment (32 mini-games)
ML Model: XGBoost (AUC-ROC: 0.8715, Threshold: {threshold})
Prediction: {risk_text.upper()}
Confidence: {prob:.2%}

Top 5 SHAP Feature Contributions:
{top5_features}

Write a concise clinical screening report with these sections.
Keep each section to 2-3 lines maximum:

1. Screening Summary
2. Key Findings
3. Risk Assessment
4. Recommended Next Steps
5. Disclaimer

Use clinical language. Be brief and precise.
"""
                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=350
                    )
                    report = response.choices[0].message.content
                    st.markdown(report)
                    st.session_state["report"] = report

                    # Download button
                    st.download_button(
                        label="📥 Download Report",
                        data=report,
                        file_name=f"child_{child_idx+1}_dyslexia_report.txt",
                        mime="text/plain"
                    )

        # ── TAB 3: Chatbot ────────────────────────────────────────────────────
        with tab3:
            st.markdown("### Ask Questions")
            st.markdown("Ask anything about dyslexia, the screening results, or next steps.")

            # Initialize chat history
            if "chat_history" not in st.session_state:
                st.session_state["chat_history"] = []

            # Display chat history
            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            # Chat input
            user_input = st.chat_input("Ask a question...")
            if user_input:
                # Add user message
                st.session_state["chat_history"].append({
                    "role": "user",
                    "content": user_input
                })
                with st.chat_message("user"):
                    st.markdown(user_input)

                # Generate response
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        system_prompt = f"""
You are a helpful AI assistant specializing in dyslexia in children.
You help parents, teachers, and clinicians understand screening results.

Context: Child {child_idx + 1} is {risk_text} with probability {prob:.2%}.
Top contributing features: {top5_features}

Rules:
- Keep answers short and clear (3-5 sentences max)
- Avoid technical ML terms unless user is a clinician
- Always recommend professional evaluation for confirmed diagnosis
- Be compassionate and reassuring
"""
                        messages = [{"role": "system", "content": system_prompt}]
                        messages += [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state["chat_history"]
                        ]

                        response = client.chat.completions.create(
                            model="llama-3.3-70b-versatile",
                            messages=messages,
                            max_tokens=200
                        )
                        reply = response.choices[0].message.content
                        st.markdown(reply)
                        st.session_state["chat_history"].append({
                            "role": "assistant",
                            "content": reply
                        })