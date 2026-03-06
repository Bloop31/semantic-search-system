import skfuzzy as fuzz
import numpy as np

class FuzzyCluster:
    def __init__(self,n_clusters=10):
        self.n_clusters=n_clusters
        self.centers=None
        self.membership=None

    def fit(self,embeddings):
        embeddings=embeddings.T
        centers, membership, _, _, _, _, _ = fuzz.cluster.cmeans(
            embeddings,
            c=self.n_clusters,
            m=2,
            error=0.005,
            maxiter=1000
        )
        self.centers=centers
        self.membership=membership

    def get_dominant_cluster(self,embedding):
        dist=np.linalg.norm(
            self.centers-embedding,
            axis=1
        )
        return int(np.argmin(dist))