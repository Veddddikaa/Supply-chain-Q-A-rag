from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_DIR = Path("data/pdfs")

rows, all_pages = [], []
for pdf in sorted(PDF_DIR.glob("*.pdf")):
    pages = PyPDFLoader(str(pdf)).load()
    for p in pages:
        p.metadata["source"] = pdf.name
        rows.append({
            "file": pdf.name,
            "page": p.metadata["page"] + 1,
            "chars": len(p.page_content.strip()),
        })
    all_pages.extend(pages)

df = pd.DataFrame(rows)

summary = df.groupby("file").agg(
    pages=("page", "count"),
    total_chars=("chars", "sum"),
    avg_chars_per_page=("chars", "mean"),
    empty_pages=("chars", lambda s: (s < 50).sum()),
).round(0)
print(summary)
print(f"\nTotal documents: {len(summary)}")
print(f"Total pages: {len(df)}")

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_documents(all_pages)
lengths = [len(c.page_content) for c in chunks]
print(f"Total chunks: {len(chunks)}")
print(f"Avg chunk length: {sum(lengths)/len(lengths):.0f} chars")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
summary["pages"].plot(kind="bar", ax=axes[0], title="Pages per document")
axes[1].hist(lengths, bins=30)
axes[1].set_title("Chunk length distribution")
axes[1].set_xlabel("characters")
plt.tight_layout()
plt.savefig("docs/eda_overview.png", dpi=150)
print("Saved docs/eda_overview.png")