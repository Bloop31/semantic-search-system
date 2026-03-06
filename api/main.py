import pickle
from fastapi import FastAPI
from pydantic import BaseModel

from src.query_engine import process_query,initialize
from src.query_engine import cache

app=FastAPI()

class Query(BaseModel):
    query:str


@app.on_event("startup")
def load_system():
    print("Loading vector store...")
    with open("data/vector_store.pkl", "rb") as f:
        vector_store = pickle.load(f)
    with open("data/cluster.pkl", "rb") as f:
        cluster_model = pickle.load(f)
    initialize(vector_store, cluster_model)
    print("System ready!")


@app.post("/query")
def query(q: Query):
    return process_query(q.query)

@app.get("/cache/stats")
def cache_stats():
    return cache.stats()

@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "cache cleared"}