import csv
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions

PROJECT_ROOT = Path("/home/azir/Documents/School/AI380H/Final Project")
RAW_DIR = PROJECT_ROOT / "data/raw"
COUNSELCHAT_CSV = RAW_DIR / "counselchat.csv"
PSYCHOED_DIR = RAW_DIR / "psychoeducation"
KB_DIR = PROJECT_ROOT / "data/knowledge_base"
CHROMA_DIR = KB_DIR / "chroma_db"

CHUNK_WORDS = 300
CHUNK_OVERLAP = 50
MAX_QA_WORDS = 400
LINE_MIN_WORDS = 15

EMBED_MODELS = {
    'mpnet': 'all-mpnet-base-v2',
    'minilm': 'all-MiniLM-L6-v2',
    'bge': 'BAAI/bge-small-en-v1.5',
}


def clean_text(text):
    text = text.replace("\r", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def word_chunks(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    words = text.split()
    if not words:
        return []
    if len(words) <= size:
        return [" ".join(words)]

    chunks = []
    start = 0
    step = size - overlap
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += step
    return chunks


def line_chunks(text, min_words=LINE_MIN_WORDS):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        return []

    chunks = []
    buf = []
    buf_words = 0
    for line in lines:
        buf.append(line)
        buf_words += len(line.split())
        if buf_words >= min_words:
            chunks.append(" ".join(buf))
            buf = []
            buf_words = 0

    if buf:
        if chunks:
            chunks[-1] = chunks[-1] + " " + " ".join(buf)
        else:
            chunks.append(" ".join(buf))
    return chunks


def paragraph_chunks(text):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if paras:
        return paras
    return [text.strip()] if text.strip() else []


def split_text(text, split):
    if split == 'word':
        return word_chunks(text)
    elif split == 'line':
        return line_chunks(text)
    elif split == 'paragraph':
        return paragraph_chunks(text)
    elif split == 'page':
        return [text] if text.strip() else []
    else:
        raise ValueError(f"unknown split: {split}")


def extract_text_from_pdf(path):
    reader = PdfReader(str(path))
    pages = [p.extract_text() or "" for p in reader.pages]
    return clean_text("\n".join(pages))


def extract_pages_from_pdf(path):
    reader = PdfReader(str(path))
    pages = []
    for p in reader.pages:
        text = clean_text(p.extract_text() or "")
        if text:
            pages.append(text)
    return pages


def extract_text_from_html(html):
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        tag.decompose()

    junk = re.compile(r"(nav|footer|header|menu|breadcrumb|skip-link|cookie|share|social|sidebar)", re.IGNORECASE)
    for tag in soup.find_all(attrs={"class": junk}):
        tag.decompose()
    for tag in soup.find_all(attrs={"id": junk}):
        tag.decompose()

    container = (
        soup.find("main")
        or soup.find("article")
        or soup.find(attrs={"id": re.compile(r"(main|content)", re.IGNORECASE)})
        or soup.find(attrs={"class": re.compile(r"(main|content)", re.IGNORECASE)})
        or soup.find("body")
        or soup
    )
    return container.get_text(separator="\n", strip=True)


def make_record(doc_id, text, source, category, doc_type):
    return {"id": doc_id, "text": text, "source": source, "category": category or "general", "doc_type": doc_type}


def load_counselchat(csv_path):
    if not csv_path.exists():
        print(f"missing {csv_path}")
        return []

    records = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            question = clean_text(row.get("questionText") or row.get("questionTitle") or "")
            answer = clean_text(row.get("answerText") or "")
            topic = (row.get("topic") or "general").strip().lower()

            if not answer:
                continue

            qa_text = f"Q: {question}\nA: {answer}"
            if len(qa_text.split()) <= MAX_QA_WORDS:
                records.append(make_record(f"counselchat_{i:05d}", qa_text, "counselchat.csv", topic, "qa_pair"))
            else:
                for j, piece in enumerate(word_chunks(answer, MAX_QA_WORDS, 40)):
                    records.append(make_record(
                        f"counselchat_{i:05d}_{j}",
                        f"Q: {question}\nA (part {j + 1}): {piece}",
                        "counselchat.csv", topic, "qa_pair",
                    ))

    print(f"counselchat: {len(records)} chunks")
    return records


def load_psychoeducation(folder, split):
    if not folder.exists():
        print(f"missing {folder}")
        return []

    records = []
    pdf_paths = sorted(folder.glob("*.pdf"))
    html_paths = sorted(list(folder.glob("*.html")) + list(folder.glob("*.htm")))
    txt_paths = sorted(folder.glob("*.txt"))

    for path in pdf_paths:
        try:
            if split == 'page':
                chunks = extract_pages_from_pdf(path)
            else:
                text = extract_text_from_pdf(path)
                chunks = split_text(text, split) if text else []
        except Exception as e:
            print(f"error reading {path.name}: {e}")
            continue

        if not chunks:
            print(f"no text in {path.name}")
            continue

        category = path.stem.lower()
        for j, chunk in enumerate(chunks):
            records.append(make_record(f"{path.stem}_{j:04d}", chunk, path.name, category, "technique_guide"))
        print(f"{path.name}: {len(chunks)} chunks")

    for path in html_paths + txt_paths:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        text = extract_text_from_html(raw) if path.suffix.lower() in (".html", ".htm") else raw
        text = clean_text(text)

        if not text:
            print(f"no text in {path.name}")
            continue

        category = path.stem.lower()
        chunks = split_text(text, split)
        for j, chunk in enumerate(chunks):
            records.append(make_record(f"{path.stem}_{j:04d}", chunk, path.name, category, "psychoeducation"))
        print(f"{path.name}: {len(chunks)} chunks")

    return records


def build_chunks(split):
    records = []
    records += load_counselchat(COUNSELCHAT_CSV)
    records += load_psychoeducation(PSYCHOED_DIR, split)

    KB_DIR.mkdir(parents=True, exist_ok=True)
    out_path = KB_DIR / f"chunks_{split}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"wrote {len(records)} chunks to {out_path}")
    return records


def load_chunks(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def collection_name(embed, split):
    return f"counseling_kb__{embed}__{split}"


def get_collection(embed, split):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODELS[embed])
    return client.get_or_create_collection(
        name=collection_name(embed, split),
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def upsert(collection, records, batch=200):
    for i in range(0, len(records), batch):
        chunk = records[i:i + batch]
        collection.upsert(
            ids=[r["id"] for r in chunk],
            documents=[r["text"] for r in chunk],
            metadatas=[{"source": r["source"], "category": r["category"], "doc_type": r["doc_type"]} for r in chunk],
        )
        print(f"upserted {i + len(chunk)}/{len(records)}")


def run(split, embed):
    chunks_path = KB_DIR / f"chunks_{split}.jsonl"
    if chunks_path.exists():
        records = load_chunks(chunks_path)
    else:
        records = build_chunks(split)

    collection = get_collection(embed, split)
    if collection.count() < len(records):
        upsert(collection, records)

    print(f"collection {collection.name} has {collection.count()} chunks")
    return collection


if __name__ == "__main__":
    import sys
    split = sys.argv[1] if len(sys.argv) > 1 else 'word'
    embed = sys.argv[2] if len(sys.argv) > 2 else 'mpnet'
    run(split, embed)
