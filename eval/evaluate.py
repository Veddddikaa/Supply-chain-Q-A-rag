import json
import re
import time
import pandas as pd
from src.rag import answer, LLM_MODEL

# Words in a question -> substring of the PDF filename it refers to
SOURCE_HINTS = {
    "supply technologies": "Supply Technologies",
    "wtw": "WTW",
    "bcg": "BCG",
    "deloitte": "Deloitte",
    "wto": "World Trade Organization",
}


def infer_source(q):
    """Use an explicit expected_source if given, else guess from the question text."""
    if q.get("expected_source"):
        return q["expected_source"]
    text = q["question"].lower()
    for hint, filename in SOURCE_HINTS.items():
        if re.search(rf"\b{re.escape(hint)}\b", text):
            return filename
    return None


with open("eval/questions.json", encoding="utf-8") as f:
    questions = json.load(f)

rows = []
for q in questions:
    kws = [k.lower() for k in q["expected_keywords"]]
    out_of_scope = any("could not find" in k for k in kws)
    expected_source = None if out_of_scope else infer_source(q)

    start = time.time()
    text, docs = answer(q["question"])
    elapsed = round(time.time() - start, 1)

    retrieved = [d.metadata["source"] for d in docs]
    if expected_source:
        retrieval_hit = any(expected_source.lower() in s.lower() for s in retrieved)
    else:
        retrieval_hit = None   # nothing to check (out-of-scope, or no document named)

    matched = [k for k in kws if k in text.lower()]
    if out_of_scope:
        keyword_hit = len(matched) > 0                 # any refusal phrase counts
        coverage = None
    else:
        keyword_hit = len(matched) == len(kws)         # all keywords must appear
        coverage = round(len(matched) / len(kws), 2)

    rows.append({
        "question": q["question"],
        "out_of_scope": out_of_scope,
        "expected_source": expected_source,
        "retrieval_hit": retrieval_hit,
        "keyword_hit": keyword_hit,
        "keyword_coverage": coverage,
        "keywords_matched": ", ".join(matched),
        "seconds": elapsed,
        "answer": text,
        "manual_correct": "",   # fill in by hand: 1 or 0
    })
    print(f"done ({elapsed}s): {q['question'][:60]}")

df = pd.DataFrame(rows)
out = f"eval/results_{LLM_MODEL.replace(':', '-')}.csv"
df.to_csv(out, index=False, encoding="utf-8-sig")

in_scope = df[~df["out_of_scope"]]
oos = df[df["out_of_scope"]]
checked = in_scope[in_scope["retrieval_hit"].notna()]

print(f"\nModel: {LLM_MODEL}")
print(f"Retrieval hit rate (in-scope): {int(checked['retrieval_hit'].astype(bool).sum())}/{len(checked)}")
print(f"All keywords found (in-scope): {int(in_scope['keyword_hit'].sum())}/{len(in_scope)}")
print(f"Avg keyword coverage (in-scope): {in_scope['keyword_coverage'].astype(float).mean():.0%}")
print(f"Out-of-scope refused: {int(oos['keyword_hit'].sum())}/{len(oos)}")
print(f"Avg response time: {df['seconds'].mean():.1f}s")
print(f"\nOpen {out} and fill the manual_correct column (1 or 0).")