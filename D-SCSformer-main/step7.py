import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

"""
原始值和预测值组合，深度聚类，轮廓系数，DB指数，CH指数
"""


class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=2):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z

def pretrain_autoencoder(epochs=10):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            x = batch[0]
            optimizer.zero_grad()
            x_recon, _ = model(x)
            loss = criterion(x_recon, x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")

def kl_divergence(p, q):
    return torch.sum(p * torch.log(p / (q + 1e-8)), dim=1).mean()

def target_distribution(q):
    weight = q**2 / q.sum(0)
    return (weight.T / weight.sum(1)).T

def train_dec(epochs=10):
    model.train()
    for epoch in range(epochs):
        with torch.no_grad():
            _, z = model(tensor_data)
            q = F.softmax(model.cluster_layer(z), dim=1).numpy()
            p = target_distribution(q)
            p = torch.FloatTensor(p)

        total_loss = 0
        for batch_idx, batch in enumerate(dataloader):
            x = batch[0]
            optimizer.zero_grad()
            _, z = model(x)
            q_batch = F.softmax(model.cluster_layer(z), dim=1)
            loss = kl_divergence(p[batch_idx * 32:(batch_idx + 1) * 32], q_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}, Loss: {total_loss / len(dataloader):.4f}")

if __name__ == '__main__':

    # 读取CSV文件
    # df = pd.read_csv('newShu.csv')
    # df = df.drop(columns=['date'])
    #
    # scaler = StandardScaler()
    # scaled_data_src = scaler.fit_transform(df)

    file_path = r'D:\PythonProject2\SCSformer-main\SCSformer-main\results\long_term_forecast_ECL_96_96 _SCSformer_tdTrue_SecondOfMinute_orgin1.0_revin0.0_convd1.0_lr0.001_lradjtype5_ftcustom_slM_ll16_pl16_dm16_nh1024_el8_dl2_df1_fc512_eb3_dttimeF_True_Exp\pred.npy'
    # 使用 numpy 的 load 函数读取 .npy 文件
    data = np.load(file_path)
    scaled_data_prict = np.resize(data, (96 * 16, 6))

    file_path = r'D:\PythonProject2\SCSformer-main\SCSformer-main\results\long_term_forecast_ECL_96_96 _SCSformer_tdTrue_SecondOfMinute_orgin1.0_revin0.0_convd1.0_lr0.001_lradjtype5_ftcustom_slM_ll16_pl16_dm16_nh1024_el8_dl2_df1_fc512_eb3_dttimeF_True_Exp\true.npy'
    data = np.load(file_path)
    scaled_data_src = np.resize(data, (96 * 16, 6))

    # 原始与预测值组合结果
    newdata = np.concatenate((scaled_data_src, scaled_data_prict), axis=0)

    # 转换为PyTorch张量
    tensor_data = torch.FloatTensor(newdata)
    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 初始化模型
    input_dim = newdata.shape[1]
    model = Autoencoder(input_dim, latent_dim=10)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    pretrain_autoencoder()

    # 提取所有数据的低维表示
    model.eval()
    with torch.no_grad():
        _, latent_features = model(tensor_data)
        latent_features = latent_features.numpy()

    # 用K-Means初始化聚类中心
    n_clusters = 10
    kmeans = KMeans(n_clusters=n_clusters)

    initial_clusters = kmeans.fit_predict(latent_features)

    # 修改模型输出层以输出聚类分布
    model.decoder = nn.Identity()  # 移除解码器，仅保留编码器
    model.cluster_layer = nn.Linear(10, n_clusters)

    # 训练DEC
    train_dec()

    model.eval()
    with torch.no_grad():
        _, z = model(tensor_data)
        q = F.softmax(model.cluster_layer(z), dim=1)
        final_clusters = torch.argmax(q, dim=1).numpy()

    print("Cluster Assignments:", final_clusters)


    # 计算聚类评价指标
    silhouette = silhouette_score(newdata, final_clusters)
    db_index = davies_bouldin_score(newdata, final_clusters)
    ch_index = calinski_harabasz_score(newdata, final_clusters)

    print(f"轮廓系数 (Silhouette Coefficient): {silhouette:.4f}")
    print(f"Davies-Bouldin 指数: {db_index:.4f}")
    print(f"Calinski-Harabasz 指数: {ch_index:.4f}")

    # 绘制聚类结果
    plt.scatter(latent_features[:, 0], latent_features[:, 1], c=final_clusters, cmap='viridis')
    plt.title("DEC Clustering Results")
    plt.show()