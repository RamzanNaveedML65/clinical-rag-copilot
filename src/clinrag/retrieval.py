import hashlib, os, re
import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

STOP = set("a an the is are do does of to in on for and or what when who how within must be i we it with after before should by can".split())

def tokens(text):
    return [w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

class Embedder:
    """EMBEDDER=st uses a real semantic model. Default is an offline hashing baseline."""
    def __init__(self):
        self.model = None
        if os.getenv("EMBEDDER") == "st":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def encode(self, texts):
        if self.model:
            return self.model.encode(texts, normalize_embeddings=True)
        out = np.zeros((len(texts), 384))
        for row, text in enumerate(texts):
            for tok in tokens(text):
                out[row, int(hashlib.md5(tok.encode()).hexdigest(), 16) % 384] += 1
        return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-9, None)

class HybridRetriever:
    def __init__(self, chunks):
        self.chunks, self.embedder = chunks, Embedder()
        vectors = self.embedder.encode([c.contextual for c in chunks])
        self.db = QdrantClient(":memory:")
        self.db.create_collection("kb", vectors_config=models.VectorParams(
            size=vectors.shape[1], distance=models.Distance.COSINE))
        self.db.upsert("kb", [models.PointStruct(id=c.id, vector=v.tolist(), payload={"roles": c.roles})
                              for c, v in zip(chunks, vectors)])
        self.bm25 = BM25Okapi([tokens(c.contextual) for c in chunks])
        self.reranker = None
        if os.getenv("RERANK") == "1":
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def search(self, query, role, mode="hybrid", k=4):
        allowed = {c.id for c in self.chunks if role in c.roles}  # access control first
        rankings = []
        if mode in ("bm25", "hybrid"):
            scores = self.bm25.get_scores(tokens(query))
            rankings.append([int(i) for i in np.argsort(-scores) if int(i) in allowed and scores[i] > 0][:10])
        if mode in ("dense", "hybrid"):
            flt = models.Filter(must=[models.FieldCondition(key="roles", match=models.MatchValue(value=role))])
            hits = self.db.query_points("kb", query=self.embedder.encode([query])[0].tolist(),
                                        query_filter=flt, limit=10).points
            rankings.append([h.id for h in hits if h.score > 0])
        fused = {}
        for ranking in rankings:  # Reciprocal Rank Fusion
            for rank, i in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:10]
        if self.reranker and best:
            s = self.reranker.predict([(query, self.chunks[i].contextual) for i in best])
            best = [i for _, i in sorted(zip(s, best), reverse=True)]
        return [(self.chunks[i], fused[i]) for i in best[:k]]
