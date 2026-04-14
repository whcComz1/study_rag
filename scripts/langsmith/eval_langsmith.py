import os
from dotenv import load_dotenv

load_dotenv()

import requests
from langsmith import evaluate

print("LANGSMITH_API_KEY =", os.getenv("LANGSMITH_API_KEY"))
print("LANGSMITH_ENDPOINT =", os.getenv("LANGSMITH_ENDPOINT"))
print("LANGSMITH_TRACING =", os.getenv("LANGSMITH_TRACING"))

DATASET_NAME = "法律法规test"


def call_rag_app(inputs: dict) -> dict:
    question = inputs["question"]

    try:
        resp = requests.post(
            "http://127.0.0.1:8000/api/chat/ask",
            json={"question": question},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()

        return {
            "answer": str(data.get("answer", "") or "").strip(),
            "context": data.get("context", ""),
            "success": True,
        }
    except Exception as e:
        return {
            "answer": "",
            "context": "",
            "success": False,
            "error": str(e),
        }


def soft_overlap_match(outputs: dict, reference_outputs: dict) -> bool:
    pred = str(outputs.get("answer", "") or "").strip()
    ref = str(reference_outputs.get("answer", "") or "").strip()

    if not pred or not ref:
        return False

    pred_chars = {ch for ch in pred if not ch.isspace()}
    ref_chars = {ch for ch in ref if not ch.isspace()}

    if not pred_chars or not ref_chars:
        return False

    overlap = len(pred_chars & ref_chars) / max(1, len(ref_chars))
    return overlap >= 0.3


evaluate(
    call_rag_app,
    data=DATASET_NAME,
    evaluators=[soft_overlap_match],
    experiment_prefix="法律法规-rag-http-eval",
)