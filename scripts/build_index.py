import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.datasets import fetch_20newsgroups
from src.embeddings import Embedder
from src.vector_store import VectorStore
from src.clustering import FuzzyCluster
import pickle

print("Starting index build...")
print("Loading dataset...")
data = fetch_20newsgroups(
    subset="all",
    remove=("headers", "footers", "quotes")
)
docs = data.data
print(f"Loaded {len(docs)} documents")
print("Generating embeddings...")

embedder = Embedder()
embeddings = embedder.embed(docs)

print("Embeddings shape:", embeddings.shape)

print("Building FAISS index...")

vector_store = VectorStore(embeddings.shape[1])
vector_store.add(embeddings, docs)

print("Training fuzzy clustering...")
cluster = FuzzyCluster(n_clusters=10)
cluster.fit(embeddings)

print("Creating data folder...")
os.makedirs("data", exist_ok=True)

print("Saving models...")
with open("data/vector_store.pkl", "wb") as f:
    pickle.dump(vector_store, f)

with open("data/cluster.pkl", "wb") as f:
    pickle.dump(cluster, f)
print("Index build complete!")