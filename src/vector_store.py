import faiss
import numpy as np

class VectorStore:
    def __init__(self,dim):
        self.index=faiss.IndexFlatIP(dim)
        self.documents=[]
    def add(self,embeddings,docs):
        self.index.add(embeddings)
        self.documents.extend(docs)
    def search(self,query_embedding,k=5):
        scores,indices=self.index.search(
            query_embedding.reshape(1,-1),
            k
        )
        results=[
            self.documents[i] for i in indices[0]
        ]
        return results,scores[0]