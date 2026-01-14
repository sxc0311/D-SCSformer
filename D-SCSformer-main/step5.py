import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

"""
原始值和预测值组合， kmean++
"""

if __name__ == '__main__':
    # 读取CSV文件
    df = pd.read_csv('Data/newShu.csv')
    df = df.drop(columns=['date'])

    scaler = StandardScaler()
    scaled_data_src = scaler.fit_transform(df)

    file_path = r'D:\PythonProject2\SCSformer-main\SCSformer-main\results\long_term_forecast_ECL_96_96 _SCSformer_tdTrue_SecondOfMinute_orgin1.0_revin0.0_convd1.0_lr0.001_lradjtype5_ftcustom_slM_ll16_pl16_dm16_nh1024_el8_dl2_df1_fc512_eb3_dttimeF_True_Exp\pred.npy'
    # 使用 numpy 的 load 函数读取 .npy 文件
    data = np.load(file_path)
    data = np.resize(data, (96 * 16, 6))

    # 数据标准化
    scaler = StandardScaler()
    scaled_data_prict = scaler.fit_transform(data)

    # 原始与预测值组合结果
    newdata = np.concatenate((scaled_data_src, scaled_data_prict), axis=0)

    k = 3
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    clusters = kmeans.fit_predict(newdata)

    plt.scatter(newdata[:, 0], newdata[:, 2], c=clusters, cmap='viridis')
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 2],
                s=300, c='red', marker='X', label='Centroids')

    plt.title('K-Means++ Clustering')
    plt.legend()
    plt.show()




