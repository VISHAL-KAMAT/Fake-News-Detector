import os
import joblib
import pandas as pd
import streamlit as st
from lime.lime_text import LimeTextExplainer
import textclean  # noqa: F401  (needed so joblib can load the cleaning step)

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()
REVIEW_LOW, REVIEW_HIGH = 0.30, 0.70   # uncertain band -> human review

SAMPLES = {
    "Sample A": ("The city council voted on Tuesday to approve a new budget for road repairs after a three-hour meeting, "
                 "officials said. The plan sets aside funds for resurfacing main streets and repairing bridges over the next two years. "
                 "A spokesman for the mayor said the work would begin in the spring, and council members from both parties "
                 "supported the measure after several amendments were adopted."),
    "Sample B": ("SHOCKING!!! You will NOT BELIEVE what they are hiding from you! Insiders reveal the secret plan that the mainstream media "
                 "refuses to show you. Share this before it gets deleted! They do not want you to know the truth about what is "
                 "really going on behind closed doors, and everyone is talking about it online right now."),
}

st.title("📰 Fake News Detector")
st.caption("NLP + Machine Learning project. A decision-support tool, not a fact-checker.")
tab1, tab2, tab3 = st.tabs(["Detector", "Model comparison", "About and limitations"])

with tab1:
    if "text" not in st.session_state:
        st.session_state["text"] = ""
    c1, c2, _ = st.columns([1, 1, 6])
    if c1.button("Load sample A"):
        st.session_state["text"] = SAMPLES["Sample A"]
    if c2.button("Load sample B"):
        st.session_state["text"] = SAMPLES["Sample B"]
    text = st.text_area("Paste a news headline and article text", key="text", height=230)

    if st.button("Analyze", type="primary"):
        if len(text.split()) < 15:
            st.warning("Please paste at least a few sentences (15+ words). Very short text gives unreliable results.")
        else:
            p_real = float(model.predict_proba([text])[0][1])
            if REVIEW_LOW < p_real < REVIEW_HIGH:
                st.warning("🟡 Uncertain: send this article to a human fact-checker.")
            elif p_real >= 0.5:
                st.success("🟢 Likely REAL (writing style matches the real-news training data)")
            else:
                st.error("🔴 Likely FAKE (writing style matches the fake-news training data)")
            m1, m2 = st.columns(2)
            m1.metric("Probability REAL", f"{p_real:.1%}")
            m2.metric("Probability FAKE", f"{1 - p_real:.1%}")
            st.progress(p_real)

            with st.spinner("Explaining the prediction (LIME)..."):
                exp = LimeTextExplainer(class_names=["Fake", "Real"], random_state=42).explain_instance(
                    text, model.predict_proba, num_features=10, num_samples=500)
                w = pd.DataFrame(exp.as_list(label=1), columns=["word", "effect"]).set_index("word")
            st.subheader("Why? Words that influenced this prediction")
            st.caption("Positive bars push towards REAL, negative bars push towards FAKE.")
            st.bar_chart(w)

with tab2:
    if os.path.exists("results.csv"):
        res = pd.read_csv("results.csv")
        st.subheader("Held-out test results")
        st.dataframe(res.round(4))
        st.bar_chart(res.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]])
    for f, cap in [("figures/roc_curves.png", "ROC curves"), ("figures/cross_dataset.png", "Generalization to an unseen dataset")]:
        if os.path.exists(f):
            st.image(f, caption=cap)

with tab3:
    st.markdown("""
**How it works:** the text is cleaned (lowercased, source tags removed, stop-words dropped, lemmatized), converted to TF-IDF features
and scored by a tuned Logistic Regression model. LIME shows which words moved the score.

**Limitations (please read):**
- The model detects the **writing style and vocabulary** of fake vs real sources in its training data. It does **not** check facts.
- Trained on English political news from 2016-2017. Accuracy drops on other topics, languages and time periods.
- Satire, opinion pieces and breaking news can be misclassified.
- Treat the output as a first-pass signal. Uncertain cases should go to a human fact-checker.
""")
