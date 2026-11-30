import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Semantic Question Detector",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Semantic Question Detector")

st.write(
    "Discover whether two questions express the same meaning "
    "using MiniLM sentence embeddings and machine learning."
)

st.divider()

question1 = st.text_area(
    "Question 1",
    placeholder="Enter your first question...",
    height=120
)

question2 = st.text_area(
    "Question 2",
    placeholder="Enter your second question...",
    height=120
)

if st.button("Check Similarity", type="primary",
             use_container_width=True):

    if not question1.strip() or not question2.strip():
        st.warning("Please enter both questions.")

    elif len(question1.strip()) < 3 or len(question2.strip()) < 3:
        st.warning("Each question must contain at least 3 characters.")

    else:
        payload = {
            "question1": question1,
            "question2": question2
        }

        try:
            with st.spinner("Analysing questions..."):

                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=120
                )

                response.raise_for_status()
                result = response.json()

            st.divider()
            st.subheader("Prediction Results")

            if result["is_duplicate"]:
                st.success("These questions are likely duplicates.")
            else:
                st.info("These questions are likely different.")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Duplicate probability",
                    f"{result['duplicate_probability']:.2%}"
                )

            with col2:
                st.metric(
                    "Semantic similarity",
                    f"{result['semantic_similarity']:.2%}"
                )

            st.caption(
                f"Decision threshold: {result['threshold']:.3f}"
            )

        except requests.exceptions.RequestException as e:
            st.error(f"Could not connect to the API: {e}")