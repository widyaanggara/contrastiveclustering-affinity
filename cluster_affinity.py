import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AffinityPropagation
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA

features = np.load("features.npy")

# 2. Preprocessing: L2 Normalize & PCA
# Untuk embedding (ResNet/Contrastive), L2 Normalization lebih cocok (setara Cosine Similarity)
# daripada StandardScaler.
features_norm = normalize(features, norm='l2')

# PCA: Coba pertahankan dimensi yang cukup tapi buang noise.
# 50 komponen biasanya cukup untuk menangkap struktur utama objek.
pca = PCA(n_components=50)
features_pca = pca.fit_transform(features_norm)
print(f"Reduced Feature Shape (PCA): {features_pca.shape}")

# 3. Clustering
# NOTE: AffinityPropagation bisa sangat sensitif. Jika hasilnya masih jelek,
# mungkin perlu ganti algoritma (misal KMeans jika tahu jumlah kelas, atau HDBSCAN).
ap = AffinityPropagation(damping=0.9, preference=None, random_state=42)
labels = ap.fit_predict(features_pca)

n_clusters = len(np.unique(labels))
print("Jumlah cluster otomatis:", n_clusters)

# Visualisasi
tsne = TSNE(n_components=2, random_state=42)
features_2d = tsne.fit_transform(features)

plt.figure(figsize=(8,6))
plt.scatter(features_2d[:,0], features_2d[:,1], c=labels, cmap="tab10", s=10)
plt.title("Affinity Propagation Clustering")
plt.colorbar(label="Cluster")
plt.show()

# Evaluation
print("Silhouette Score:", silhouette_score(features, labels))
