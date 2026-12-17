import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

load_dotenv()

DB_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

PROMPT = """You are a supply chain research assistant. Answer the question using the context below.
Use only information from the context. If the context contains partial or related information, answer with what it does say.
Only if the context is completely unrelated to the question, reply exactly: "I could not find this in the provided documents."
Cite sources inline like [1], [2] matching the numbered context blocks.
Be concise.

Context:
{context}

Question: {question}

Answer:"""

_store = None
_llm = None


def _get_store():
    global _store
    if _store is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        _store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return _store


def _get_llm():
    global _llm
    if _llm is None:
        _llm = ChatOllama(
            model=LLM_MODEL,
            temperature=0,
            num_ctx=4096,       # room for 4 chunks plus the prompt
            num_predict=500,    # cap answer length
        )
    return _llm


def retrieve(question: str, k: int = 5):
    return _get_store().similarity_search(question, k=k)

def build_prompt(question: str, docs) -> str:
    context = "\n\n".join(
        f"[{i+1}] (Source: {d.metadata['source']}, p.{d.metadata['page'] + 1})\n{d.page_content}"
        for i, d in enumerate(docs)
    )
    return PROMPT.format(context=context, question=question)


def stream_answer(question: str, docs):
    """Yield the answer piece by piece (local models are slow, so streaming helps)."""
    for chunk in _get_llm().stream(build_prompt(question, docs)):
        yield chunk.content


def answer(question: str, k: int = 5):
    docs = retrieve(question, k)
    response = _get_llm().invoke(build_prompt(question, docs))
    return response.content, docs


if __name__ == "__main__":
    print(f"Supply Chain RAG ({LLM_MODEL}). Type 'exit' to quit.\n")
    while True:
        q = input("Question: ").strip()
        if q.lower() in {"exit", "quit", "q"}:
            break
        if not q:
            continue

        docs = retrieve(q)
        print("\nAnswer: ", end="", flush=True)
        for piece in stream_answer(q, docs):
            print(piece, end="", flush=True)

        print("\n\nSources:")
        for i, d in enumerate(docs, 1):
            print(f"[{i}] {d.metadata['source']} p.{d.metadata['page'] + 1}")
        print("-" * 60 + "\n")