import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

"""
原始值和预测值组合， kmean++ ，轮廓系数、CH指数、DB指数
"""

if __name__ == '__main__':
    # 读取CSV文件
    df = pd.read_csv('Data/newShu.csv')
    df = df.drop(columns=['date'])

    scaler = StandardScaler()
    scaled_data_src = scaler.fit_transform(df)

    file_path = r'D:\PythonProject2\SCSformer-main\SCSformer-main\results\long_term_forecast_ECL_96_96 _SCSformer_tdTrue_SecondOfMinute_orgin1.0_revin0.0_convd1.0_lr0.001_lradjtype5_ftcustom_slM_ll16_pl16_dm16_nh1024_el8_dl2_df1_fc512_eb3_dttimeF_True_Exp\pred.npy'
    data = np.load(file_path)
    scaled_data_prict = np.resize(data, (96 * 16, 6))



    # 原始与预测值组合结果
    newdata = np.concatenate((scaled_data_src, scaled_data_prict), axis=0)

    # 使用 K-Means++ 进行聚类
    k = 3
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    clusters = kmeans.fit_predict(newdata)

    # 绘制聚类结果
    plt.scatter(newdata[:, 0], newdata[:, 2], c=clusters, cmap='viridis')
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 2],
                s=300, c='red', marker='X', label='Centroids')

    plt.title('K-Means++ Clustering')
    plt.legend()
    plt.show()

    # 计算聚类评价指标

    silhouette = silhouette_score(newdata, clusters)
    db_index = davies_bouldin_score(newdata, clusters)
    ch_index = calinski_harabasz_score(newdata, clusters)

    print(f"轮廓系数 (Silhouette Coefficient): {silhouette:.4f}")
    print(f"Davies-Bouldin 指数: {db_index:.4f}")
    print(f"Calinski-Harabasz 指数: {ch_index:.4f}")