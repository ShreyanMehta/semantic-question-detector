# Semantic Duplicate Question Detection

An end-to-end NLP application that predicts whether two questions express the same meaning, even when they use different wording.

**Live demo:** https://semantic-question-detector.streamlit.app/  
**Source code:** https://github.com/ShreyanMehta/semantic-question-detector

The application uses Sentence Transformers to convert questions into semantic embeddings, pairwise feature engineering to represent the relationship between two questions, and a Logistic Regression classifier to estimate whether the pair is a duplicate.

---

## Demo

Open the [live application](https://semantic-question-detector.streamlit.app/), enter two questions, and select **Check Similarity**.

The application returns:
- A duplicate / non-duplicate prediction
- The model-estimated duplicate probability
- Cosine semantic similarity between the two question embeddings
- The decision threshold used by the classifier

> The duplicate probability is the classifier's estimated probability, not a guarantee that two questions are equivalent. The cosine similarity and classifier probability are different quantities.

---

## Problem statement

Question-answering platforms often receive multiple questions that ask essentially the same thing. Detecting semantic duplicates can help reduce repeated content, improve search, and organize question collections.

A simple word-overlap method can miss paraphrases. For example:

- "How can I learn Python?"
- "What is the best way to start learning Python?"

These questions share intent despite having different wording. This project uses contextual sentence embeddings to represent meaning rather than relying only on exact word matches.

## Approach

### 1. Data preparation

The project uses the Quora Question Pairs dataset, accessed through the Hugging Face dataset `sentence-transformers/quora-duplicates` (`pair-class` configuration).

The question pairs are cleaned by removing missing values, converting question text to strings, trimming whitespace, and removing empty questions.

### 2. Sentence embeddings

Each question is encoded using the pretrained `sentence-transformers/all-MiniLM-L6-v2` model.

- Embedding dimension: **384**
- Embeddings are L2-normalized.
- Cosine similarity can therefore be calculated using the dot product of the two normalized embeddings.

### 3. Pairwise feature engineering

For question embeddings \(u\) and \(v\), two symmetric feature blocks are concatenated:

\[
x = [\,|u-v|,\; u \odot v\,]
\]

where:
- \(|u-v|\) is the element-wise absolute difference.
- \(u \odot v\) is the element-wise product.

Each block has 384 features, giving a **768-dimensional feature vector** for each question pair. These features are symmetric: swapping the order of the two questions does not change the feature vector.

### 4. Classification

A Logistic Regression classifier predicts whether the pair is a duplicate. A decision threshold selected using the validation set is used to convert the predicted duplicate probability into a binary decision.

### 5. Baselines

The experiments included:
- A TF-IDF cosine-similarity baseline
- MiniLM embedding cosine similarity
- Logistic Regression trained on engineered MiniLM pair features

This provides a progression from lexical similarity to contextual embeddings and a learned pair classifier.

---

## Model results

The latest reported held-out test results are:

| Metric | Result |
|---|---:|
| ROC-AUC | **0.8914** |
| Accuracy | **0.80** |
| Duplicate-class precision | **0.67** |
| Duplicate-class recall | **0.88** |
| Duplicate-class F1-score | **0.76** |

The reported evaluation used a stratified 70% / 15% / 15% train-validation-test split. The decision threshold was selected using validation data.

**Evaluation caveat:** Before treating these numbers as final benchmark results, verify that the same underlying question IDs do not appear across training, validation, and test partitions. A random split of question *pairs* can place a question in more than one partition, which can make test performance optimistic. If question IDs are available, use a group-aware split or otherwise explicitly audit question overlap. Update this section after that audit.

The model's precision/recall balance also depends on the chosen threshold. A higher recall means more true duplicates are found, but the system may also label more non-duplicate pairs as duplicates.

---

## Application architecture

The deployed Streamlit application loads the inference pipeline directly. The repository also contains a FastAPI backend that exposes the same prediction logic as a REST API for local use or a future separate backend deployment.

```mermaid
flowchart TD
    A[User enters Question 1 and Question 2] --> B[Streamlit interface]
    B --> C[Load cached inference function]
    C --> D[MiniLM sentence encoder]
    D --> E[Two normalized 384-dimensional embeddings]
    E --> F[Pairwise feature engineering]
    F --> G[Absolute difference: 384 features]
    F --> H[Element-wise product: 384 features]
    G --> I[Concatenate: 768 features]
    H --> I
    I --> J[Logistic Regression classifier]
    J --> K[Duplicate probability]
    K --> L[Validation-selected threshold]
    L --> M[Duplicate / non-duplicate result]
    E --> N[Cosine similarity]
    M --> O[Streamlit results]
    N --> O
```

### Deployment layout

```mermaid
flowchart LR
    U[Public user] --> S[Streamlit Community Cloud]
    S --> M[MiniLM + Logistic Regression]
    M --> S
    S --> U

    D[GitHub repository] -. source and artifacts .-> S
    F[FastAPI backend] -. separate API implementation .-> M
```

The FastAPI backend is **not** in the live Streamlit request path. The deployed app performs inference directly in Streamlit.

---

## Repository structure

```text
semantic-question-detector/
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── model.py
│   ├── artifacts/
│   │   ├── classifier.joblib
│   │   └── config.json
│   └── requirements.txt
├── frontend/
│   ├── app.py
│   └── requirements.txt
├── notebooks/
│   └── model_training.ipynb
├── README.md
└── .gitignore
```

If your actual repository uses different filenames or folders, update this tree to match it.

---

## Run locally

### Prerequisites

- Python 3.10 or a compatible version supported by the installed dependencies
- Git

### 1. Clone the repository

```bash
git clone https://github.com/ShreyanMehta/semantic-question-detector.git
cd semantic-question-detector
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install frontend dependencies

```bash
pip install -r frontend/requirements.txt
```

### 4. Run the Streamlit application

Run this command from the repository root:

```bash
streamlit run frontend/app.py
```

The first run may take longer because the pretrained MiniLM model needs to be downloaded and loaded.

### Run the FastAPI backend separately

To run the REST API locally, install its dependencies and start Uvicorn from the repository root:

```bash
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload
```

Then open:
- API root: http://127.0.0.1:8000/
- Health check: http://127.0.0.1:8000/health
- Interactive Swagger documentation: http://127.0.0.1:8000/docs

The Streamlit frontend currently performs direct model inference; it does not need the FastAPI server running.

---

## Technologies

- **Python** — application and model implementation
- **Hugging Face Datasets** — dataset access
- **Sentence Transformers** — semantic sentence embeddings
- **all-MiniLM-L6-v2** — pretrained embedding model
- **Scikit-learn** — TF-IDF baseline and Logistic Regression classifier
- **NumPy** — pairwise feature construction
- **FastAPI** — REST API
- **Pydantic** — API request validation
- **Streamlit** — interactive web interface
- **Git / GitHub** — version control and source hosting
- **Streamlit Community Cloud** — public application deployment

---

## Limitations

- The model is trained and evaluated on Quora-style question pairs; performance may differ on questions from other domains.
- A duplicate prediction is not a substitute for human review in high-impact applications.
- Logistic Regression's predicted probability may not be perfectly calibrated.
- The decision threshold changes the precision-recall trade-off.
- The embedding model is pretrained and used as a feature extractor; this project does not fine-tune MiniLM.
- The test metrics should be revalidated after auditing question-level overlap across data splits.

## Possible future improvements

- Audit or redesign the split to prevent question-level leakage.
- Add batch prediction for multiple question pairs.
- Add probability calibration and threshold analysis.
- Compare against fine-tuned Sentence-BERT / cross-encoder models.
- Add model explainability and representative error analysis.
- Add automated tests and continuous integration.
- Add latency and memory benchmarks for deployment.

---

## License

This project is distributed under the license specified in the repository. If no license file is present yet, add one before describing the project as open source.
