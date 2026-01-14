import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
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
            assigned_centers = torch.tensor(cluster_centers[assignments], dtype=torch.float32).to(device)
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

# -------- 主程序 --------
if __name__ == '__main__':
    # 加载原始数据
    file_path_true = r'D:\PythonProject2\SCSformer-main\SCSformer-main\results\long_term_forecast_ECL_96_96 _SCSformer_tdTrue_SecondOfMinute_orgin1.0_revin0.0_convd1.0_lr0.001_lradjtype5_ftcustom_slM_ll16_pl16_dm16_nh1024_el8_dl2_df1_fc512_eb3_dttimeF_True_Exp\true.npy'
    data_true = np.load(file_path_true)  # 加载原始数据
    data_true = np.resize(data_true, (96 * 16, 6))  # 重塑数据为 (样本数, 特征数)

    # 转为张量
    tensor_data = torch.FloatTensor(data_true)
    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 初始化模型
    input_dim = data_true.shape[1]  # 输入维度 (特征数)
    latent_dim = 4  # 潜在空间维度
    n_clusters = 5  # 聚类的簇数

    # 检测设备并将模型加载到相同设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DCNAutoencoder(input_dim, latent_dim).to(device)

    # 初次提取潜在特征 -> 初始化聚类中心
    with torch.no_grad():
        z_init, _ = model(tensor_data.to(device))
        z_init = z_init.cpu().numpy()

    # 使用原始潜在特征随机初始化聚类中心
    cluster_centers = np.random.rand(n_clusters, latent_dim)

    # 训练 DCN 模型
    train_dcn(model, dataloader, cluster_centers, n_clusters, epochs=100, gamma=0.1, device=device)

    # 最终提取潜在特征 -> 聚类
    model.eval()
    with torch.no_grad():
        latent_features, _ = model(tensor_data.to(device))
        latent_features = latent_features.cpu().numpy()

    # 聚类结果
    distances = np.linalg.norm(latent_features[:, None, :] - cluster_centers[None, :, :], axis=2)
    final_clusters = np.argmin(distances, axis=1)

    # 聚类评价指标：
    silhouette = silhouette_score(data_true, final_clusters)  # 计算轮廓系数
    db_index = davies_bouldin_score(data_true, final_clusters)  # 计算 DB 指数
    ch_index = calinski_harabasz_score(data_true, final_clusters)  # 计算 CH 指数

    print("输入数据的特征数:", data_true.shape[1])
    print(f"轮廓系数 (Silhouette Coefficient): {silhouette:.4f}")
    print(f"Davies-Bouldin 指数 (DB Index): {db_index:.4f}")
    print(f"Calinski-Harabasz 指数 (CH Index): {ch_index:.4f}")

    # 可视化聚类结果
    plt.scatter(latent_features[:, 0], latent_features[:, 1], c=final_clusters, cmap='viridis', s=30)
    plt.title("DCN Deep Clustering Results")
    plt.xlabel("Latent Feature 1")
    plt.ylabel("Latent Feature 2")
    plt.colorbar(label="Cluster")
    plt.show()