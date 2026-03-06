from src.embeddings import Embedder
from src.vector_store import VectorStore
from src.clustering import FuzzyCluster
from src.cache import SemanticCache

embedder = Embedder()
cache = SemanticCache()
vector_store = None
cluster_model = None

def initialize(store, cluster):
    global vector_store
    global cluster_model
    vector_store = store
    cluster_model = cluster

def process_query(query):
    if vector_store is None or cluster_model is None:
        raise RuntimeError("System not initialized")
    emb = embedder.embed([query])[0]
    hit, entry, sim = cache.lookup(emb)
    if hit:
        return {
            "query": query,
            "cache_hit": True,
            "matched_query": entry["query"],
            "similarity_score": float(sim),
            "result": entry["result"],
            "dominant_cluster": entry["cluster"]
        }
    results, scores = vector_store.search(emb)
    cluster = cluster_model.get_dominant_cluster(emb)
    cache.store(query, emb, results, cluster)
    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": results,
        "dominant_cluster": int(cluster)
    }