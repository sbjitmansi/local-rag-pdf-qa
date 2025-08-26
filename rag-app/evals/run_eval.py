import json

from app.store import get_vectorstore

def eval_hit_rate(qa_file="evals/qa.jsonl", top_k=3):
    vs = get_vectorstore("./chroma_db")
    total, hits = 0, 0
    with open(qa_file) as f:
        for line in f:
            data = json.loads(line)
            q, a = data["question"], data["answer"]
            docs = vs.similarity_search(q, k=top_k)
            if any(a.lower() in d.page_content.lower() for d in docs):
                hits += 1
            total += 1
    return {"retrieval_hit_rate": hits/total if total else 0}

if __name__ == "__main__":
    print(eval_hit_rate())
