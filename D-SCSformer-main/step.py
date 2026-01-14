import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

"""
原始值， kmean++
"""

# 读取CSV文件
df = pd.read_csv('Data/newShu.csv')
df = df.drop(columns=['date'])

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
k = 3
kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
clusters = kmeans.fit_predict(scaled_data)
df['Cluster'] = clusters
plt.scatter(scaled_data[:, 0], scaled_data[:, 2], c=clusters, cmap='viridis')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 2],
            s=300, c='red', marker='X', label='Centroids')
plt.xlabel(df.columns[0])
plt.ylabel(df.columns[2])
plt.title('K-Means++ Clustering')
plt.legend()
plt.show()
