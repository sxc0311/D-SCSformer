import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import matplotlib.pyplot as plt

# -------- DCN 自编码器模型 --------
class DCNAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(DCNAutoencoder, self).__init__()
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
        return z, x_recon

# -------- DCN 训练函数 --------
def train_dcn(model, dataloader, cluster_centers, n_clusters, epochs=100, gamma=0.1, device='cpu'):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        recon_loss_total = 0
        cluster_loss_total = 0

        for batch in dataloader:
            # 将数据移到相同设备
            x = batch[0].to(device)  # 确保数据 x 在 GPU 或 CPU 上
            optimizer.zero_grad()

            # 前向传播
            z, x_recon = model(x)

            # 计算重建损失
            recon_loss = criterion(x_recon, x)

            # 计算聚类损失
            z_np = z.detach().cpu().numpy()
            distances = np.linalg.norm(z_np[:, None, :] - cluster_centers[None, :, :], axis=2)
            assignments = np.argmin(distances, axis=1)
            assigned_centers = torch.tensor(cluster_centers[assignments], dtype=torch.float32).to(device)  # 将聚类中心移到相同设备
            cluster_loss = ((z - assigned_centers) ** 2).sum(1).mean()

            # 总损失 = 重建损失 + 聚类损失
            loss = recon_loss + gamma * cluster_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            recon_loss_total += recon_loss.item()
            cluster_loss_total += cluster_loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Total Loss: {total_loss:.4f}, Recon Loss: {recon_loss_total:.4f}, Cluster Loss: {cluster_loss_total:.4f}")

    return model

# -------- 主程序 ---------
if __name__ == '__main__':
    # 加载数据
    #file_path_pred = r'D:\PythonProject2\SCSformer-main\SCSformer-main\results\long_term_forecast_ECL_96_96 _SCSformer_tdTrue_SecondOfMinute_orgin1.0_revin0.0_convd1.0_lr0.001_lradjtype5_ftcustom_slM_ll16_pl16_dm16_nh1024_el8_dl2_df1_fc512_eb3_dttimeF_True_Exp\pred.npy'
    file_path_true = r'D:\PythonProject2\SCSformer-main\SCSformer-main\results\long_term_forecast_ECL_96_96 _SCSformer_tdTrue_SecondOfMinute_orgin1.0_revin0.0_convd1.0_lr0.001_lradjtype5_ftcustom_slM_ll16_pl16_dm16_nh1024_el8_dl2_df1_fc512_eb3_dttimeF_True_Exp\true.npy'

    #data_pred = np.load(file_path_pred)
    #data_pred = np.resize(data_pred, (96 * 16, 6))

    data_true = np.load(file_path_true)
    data_true = np.resize(data_true, (96 * 16, 6))

    #newdata = np.concatenate((data_true, data_pred), axis=0)
    newdata = np.concatenate((data_true), axis=0)
    tensor_data = torch.FloatTensor(newdata)
    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 初始化模型
    input_dim = newdata.shape[1]
    latent_dim = 3
    n_clusters = 5


    # 检测设备并将模型加载到相同设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 检测设备
    model = DCNAutoencoder(input_dim, latent_dim).to(device)  # 将模型加载到设备
    tensor_data = tensor_data.to(device)  # 将数据加载到设备

    # 初次提取特征 -> KMeans初始化聚类中心
    with torch.no_grad():
        z_init, _ = model(tensor_data)
        z_init = z_init.cpu().numpy()

    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(z_init)
    cluster_centers = kmeans.cluster_centers_

    # 训练DCN
    train_dcn(model, dataloader, cluster_centers, n_clusters, epochs=100, gamma=0.1, device=device)

    # 提取最终特征 -> 聚类
    model.eval()
    with torch.no_grad():
        latent_features, _ = model(tensor_data)
        latent_features = latent_features.cpu().numpy()

    final_clusters = KMeans(n_clusters=n_clusters, random_state=42).fit_predict(latent_features)

    # 聚类评价指标
    silhouette = silhouette_score(newdata, final_clusters)
    db_index = davies_bouldin_score(newdata, final_clusters)
    ch_index = calinski_harabasz_score(newdata, final_clusters)

    print("输入数据的特征数:", newdata.shape[1])
    print(f"轮廓系数 (Silhouette Coefficient): {silhouette:.4f}")
    print(f"Davies-Bouldin 指数: {db_index:.4f}")
    print(f"Calinski-Harabasz 指数: {ch_index:.4f}")

    # 可视化
    plt.scatter(latent_features[:, 0], latent_features[:, 1], c=final_clusters, cmap='viridis')
    plt.title("DCN Clustering Results")
    plt.show()