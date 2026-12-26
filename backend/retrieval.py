import hashlib
import json
from pathlib import Path
from threading import Lock
from .config import DATA_DIR, INDEX_DIR, EMBEDDING_MODEL, TOP_K, configure_cache
from .core import Chunk

configure_cache()

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_chunks(data_dir=DATA_DIR):
    from pypdf import PdfReader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    for pdf in sorted(data_dir.glob("*.pdf")):
        for number, page in enumerate(PdfReader(pdf).pages, 1):
            content = (page.extract_text() or "").strip()
            for text in splitter.split_text(content):
                if text.strip():
                    chunks.append(Chunk(text.strip(), pdf.name, number))
    if not chunks:
        raise RuntimeError(f"No extractable PDF text found in {data_dir}")
    return chunks

def make_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")

def build_index(data_dir=DATA_DIR, index_dir=INDEX_DIR):
    import faiss
    import numpy as np
    chunks = load_chunks(data_dir)
    embedding_model = make_encoder()
    texts = [chunk.text for chunk in chunks]
    embeddings = embedding_model.encode(texts, normalize_embeddings=True)
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    index_dir.mkdir(parents=True, exist_ok=True)
    manifest = index_dir / "manifest.json"
    manifest.unlink(missing_ok=True)
    faiss.write_index(index, str(index_dir / "index.faiss"))
    (index_dir / "chunks.json").write_text(json.dumps([c.json() for c in chunks], ensure_ascii=False, indent=2), encoding="utf-8")
    manifest.write_text(json.dumps({"embedding_model": EMBEDDING_MODEL, "chunks": len(chunks), "dimension": index.d, "pdfs": {p.name: file_hash(p) for p in sorted(data_dir.glob('*.pdf'))}, "index_sha256": file_hash(index_dir / 'index.faiss'), "metadata_sha256": file_hash(index_dir / 'chunks.json')}, indent=2), encoding="utf-8")
    return len(chunks)

class Retriever:
    def __init__(self, index_dir=INDEX_DIR, data_dir=DATA_DIR):
        self.index_dir = Path(index_dir)
        self.data_dir = Path(data_dir)
        self.lock = Lock()
        self.model = self.index = self.chunks = None

    def _load(self):
        import faiss
        manifest = json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["embedding_model"] != EMBEDDING_MODEL or manifest["pdfs"] != {p.name: file_hash(p) for p in sorted(self.data_dir.glob("*.pdf"))}:
            raise RuntimeError("Sources or embedding model changed; rebuild the index.")
        if file_hash(self.index_dir / "index.faiss") != manifest["index_sha256"] or file_hash(self.index_dir / "chunks.json") != manifest["metadata_sha256"]:
            raise RuntimeError("Index files failed integrity verification; rebuild the index.")
        chunks = json.loads((self.index_dir / "chunks.json").read_text(encoding="utf-8"))
        index = faiss.read_index(str(self.index_dir / "index.faiss"))
        if len(chunks) != index.ntotal or index.d != manifest["dimension"]:
            raise RuntimeError("Index metadata mismatch; rebuild the index.")
        model = make_encoder()
        self.chunks = [Chunk(**c) for c in chunks]
        self.index = index
        self.model = model

    def search(self, question, k=TOP_K):
        import numpy as np
        with self.lock:
            if self.model is None:
                self._load()
            query_embedding = self.model.encode([question], normalize_embeddings=True)
            embedding = np.ascontiguousarray(query_embedding, dtype=np.float32)
            scores, ids = self.index.search(embedding, min(k, len(self.chunks)))
            results = []
            for score, i in zip(scores[0], ids[0]):
                if i >= 0:
                    chunk = self.chunks[i]
                    results.append(Chunk(
                        chunk.text,
                        chunk.source,
                        chunk.page,
                        round(float(score), 4)
                    ))
            return results
