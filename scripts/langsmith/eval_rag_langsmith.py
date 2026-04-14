import os
from dotenv import load_dotenv
import requests
from langsmith import evaluate

load_dotenv()

DATASET_NAME = "RAG召回jsonl"
EXPERIMENT_PREFIX = "dense-rag-baseline"

BASE_URL = "http://127.0.0.1:8000"


def call_rag_app(inputs: dict) -> dict:
    """
    调用当前 RAG 接口。
    现在先评估 dense-only 版本。
    以后接入 BM25 / RRF 后，只需要改 payload 即可复用。
    """
    question = inputs["question"]

    try:
        resp = requests.post(
            f"{BASE_URL}/api/chat/ask",
            json={
                "question": question,
                # 以后你可以在这里扩展：
                # "retrieval_mode": "dense"
                # "retrieval_mode": "hybrid"
                # "fusion_mode": "rrf"
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()

        return {
            "answer": str(data.get("answer", "") or "").strip(),
            "context": data.get("context", ""),
            "retrieved_hits": data.get("retrieved_hits", []),
            "success": True,
        }
    except Exception as e:
        return {
            "answer": "",
            "context": "",
            "retrieved_hits": [],
            "success": False,
            "error": str(e),
        }


def service_success(*, outputs: dict) -> bool:
    """
    服务是否成功返回
    """
    return bool(outputs.get("success", False))


def answer_soft_overlap(*, outputs: dict, reference_outputs: dict) -> bool:
    """
    弱答案匹配：
    用字符集合重叠做一个很宽松的判断。
    适合作为 baseline。
    """
    pred = str(outputs.get("answer", "") or "").strip()
    ref = str(reference_outputs.get("reference_answer", "") or "").strip()

    if not pred or not ref:
        return False

    pred_chars = {ch for ch in pred if not ch.isspace()}
    ref_chars = {ch for ch in ref if not ch.isspace()}

    if not pred_chars or not ref_chars:
        return False

    overlap = len(pred_chars & ref_chars) / max(1, len(ref_chars))
    return overlap >= 0.3


def retrieval_hit_at_k(*, outputs: dict, reference_outputs: dict) -> bool:
    """
    检索命中评估：
    只要 top-k 里命中 expected_doc_id 或 expected_section_title，就算成功。
    """
    hits = outputs.get("retrieved_hits", []) or []

    expected_doc_id = reference_outputs.get("expected_doc_id")
    expected_section_title = reference_outputs.get("expected_section_title")

    if not hits:
        return False

    for hit in hits:
        if expected_doc_id is not None and hit.get("doc_id") == str(expected_doc_id):
            return True

        # 如果你的 /api/chat/ask 返回的 retrieved_hits 里目前没有 section_title，
        # 这里先跳过；以后你可以把 section_title 一起返回再启用。
        if expected_section_title is not None and hit.get("section_title") == str(expected_section_title):
            return True

    return False


def answer_non_empty(*, outputs: dict) -> bool:
    """
    答案是否非空
    """
    return bool(str(outputs.get("answer", "") or "").strip())


if __name__ == "__main__":
    print("LANGSMITH_API_KEY =", os.getenv("LANGSMITH_API_KEY"))
    print("LANGSMITH_ENDPOINT =", os.getenv("LANGSMITH_ENDPOINT"))
    print("LANGSMITH_TRACING =", os.getenv("LANGSMITH_TRACING"))

    results = evaluate(
        call_rag_app,
        data=DATASET_NAME,
        evaluators=[
            service_success,
            answer_non_empty,
            answer_soft_overlap,
            retrieval_hit_at_k,
        ],
        experiment_prefix=EXPERIMENT_PREFIX,
    )

    print(results)