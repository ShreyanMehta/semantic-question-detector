import json
import joblib
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

# Load configuration
with open(ARTIFACT_DIR / "config.json") as f:
    config = json.load(f)

THRESHOLD = config["threshold"]

# Load trained classifier
classifier = joblib.load(
    ARTIFACT_DIR / "classifier.joblib"
)

# Load MiniLM
embedding_model = SentenceTransformer(
    config["model_name"]
)


def predict_similarity(question1, question2):

    # Generate embeddings
    embeddings = embedding_model.encode(
        [question1, question2],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    q1 = embeddings[0].reshape(1, -1)
    q2 = embeddings[1].reshape(1, -1)

    # Calculate cosine similarity
    similarity = float(np.dot(q1[0], q2[0]))

    # Construct features exactly as during training
    features = np.concatenate([
        np.abs(q1 - q2),
        q1 * q2
    ], axis=1)

    # Predict duplicate probability
    probability = float(
        classifier.predict_proba(features)[0][1]
    )

    # Apply validation-selected threshold
    is_duplicate = probability >= THRESHOLD

    return {
        "is_duplicate": bool(is_duplicate),
        "duplicate_probability": probability,
        "semantic_similarity": similarity,
        "threshold": THRESHOLD
    }