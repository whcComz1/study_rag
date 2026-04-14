import os

os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["TRANSFORMERS_CACHE"] = r"D:\hf_cache\transformers"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = r"D:\hf_cache\sentence_transformers"

print("HF_HOME =", os.getenv("HF_HOME"))
print("TRANSFORMERS_CACHE =", os.getenv("TRANSFORMERS_CACHE"))
print("SENTENCE_TRANSFORMERS_HOME =", os.getenv("SENTENCE_TRANSFORMERS_HOME"))

from sentence_transformers import CrossEncoder

model = CrossEncoder(
    "BAAI/bge-reranker-base",
    max_length=512,
)

print("Reranker model downloaded successfully.")