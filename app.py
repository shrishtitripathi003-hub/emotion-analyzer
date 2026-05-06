import streamlit as st
from transformers import pipeline
import pandas as pd

# Page config
st.set_page_config(page_title="AI Emotion Analyzer", page_icon="🔥")

st.title("🔥 AI Emotion Analyzer")
st.write("Analyze emotions in text using Transformer model")

# Load model
@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None
    )

classifier = load_model()

# Input
text = st.text_area("Enter your text:")

if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Please enter text")
    else:
        result = classifier(text)

        st.subheader("Detected Emotions:")

        # Show results
        for res in result[0]:
            st.write(f"{res['label']} : {res['score']:.2f}")

        # Chart
        labels = [res['label'] for res in result[0]]
        scores = [res['score'] for res in result[0]]

        df = pd.DataFrame({"Emotion": labels, "Score": scores})

        st.subheader("Emotion Distribution")
        st.bar_chart(df.set_index("Emotion"))
        # ================= CSV UPLOAD FEATURE ================= #

st.divider()
st.header("📂 Bulk Emotion Analysis (CSV Upload)")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # Check column
    if "text" not in df.columns:
        st.error("CSV must contain a 'text' column")
    else:
        st.write("📊 Uploaded Data:")
        st.dataframe(df.head())

        results = []

        with st.spinner("Analyzing data..."):
            for t in df["text"]:
                res = classifier(t)[0]
                top_emotion = max(res, key=lambda x: x['score'])['label']
                results.append(top_emotion)

        df["Emotion"] = results

        st.success("Analysis Complete ✅")

        st.write("📈 Processed Data:")
        st.dataframe(df)

        st.subheader("Emotion Distribution (Bulk)")
        st.bar_chart(df["Emotion"].value_counts())