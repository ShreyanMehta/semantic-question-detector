
import sys
from pathlib import Path

import streamlit as st

# Add project root to Python path so we can import backend.model
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Semantic Question Detector",
    page_icon="🧠",
    layout="centered"
)


# Load the model only once and reuse it across interactions
@st.cache_resource
def load_predictor():
    from backend.model import predict_similarity
    return predict_similarity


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

if st.button(
    "Check Similarity",
    type="primary",
    use_container_width=True
):

    if not question1.strip() or not question2.strip():
        st.warning("Please enter both questions.")

    elif len(question1.strip()) < 3 or len(question2.strip()) < 3:
        st.warning("Each question must contain at least 3 characters.")

    else:
        try:
            with st.spinner("Loading model and analysing questions..."):

                predict_similarity = load_predictor()

                result = predict_similarity(
                    question1.strip(),
                    question2.strip()
                )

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
                    f'{result["duplicate_probability"]:.2%}'
                )

            with col2:
                st.metric(
                    "Semantic similarity",
                    f'{result["semantic_similarity"]:.2%}'
                )

            st.caption(
                f'Decision threshold: {result["threshold"]:.3f}'
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.info("Check the application logs for more details.")
