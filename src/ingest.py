import shutil
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PDF_DIR = Path("data/pdfs")
DB_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_pdfs():
    docs = []
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        pages = PyPDFLoader(str(pdf)).load()
        for p in pages:
            p.metadata["source"] = pdf.name
        docs.extend(pages)
    return docs


def build_index():
    docs = load_pdfs()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = [c for c in splitter.split_documents(docs) if len(c.page_content.strip()) > 50]
    print(f"Loaded {len(docs)} pages -> {len(chunks)} chunks")

    if Path(DB_DIR).exists():
        shutil.rmtree(DB_DIR)   # rebuild cleanly to avoid duplicates

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    print(f"Index saved to {DB_DIR}/")


if __name__ == "__main__":
    build_index()