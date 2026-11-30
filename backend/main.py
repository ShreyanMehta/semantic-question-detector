from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.model import predict_similarity


app = FastAPI(
    title="Semantic Question Detector API",
    description="Detects semantic duplicates between two questions using MiniLM and Logistic Regression.",
    version="1.0.0"
)


class QuestionPair(BaseModel):

    question1: str = Field(
        min_length=3,
        max_length=1000
    )

    question2: str = Field(
        min_length=3,
        max_length=1000
    )


@app.get("/")
def home():
    return {
        "message": "Semantic Question Detector API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict")
def predict(pair: QuestionPair):

    q1 = pair.question1.strip()
    q2 = pair.question2.strip()

    if not q1 or not q2:
        raise HTTPException(
            status_code=400,
            detail="Both questions must contain text."
        )

    try:
        result = predict_similarity(q1, q2)
        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed."
        )