import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# Set pandas display options to avoid truncating the output
pd.set_option('display.max_columns', None)  # Show all columns
pd.set_option('display.max_rows', None)     # Show all rows
pd.set_option('display.width', None)        # Don't limit the width of the output
pd.set_option('display.max_colwidth', None) # Show full content of each column

# File path to the data
file_path = r"D:\PythonProject2\SCSformer-main\SCSformer-main\newShu2.csv"  # Update with your file path

# 1. Read the data
data = pd.read_csv(file_path)

# 2. Check the first few rows to ensure the format is correct
print(data.head())

# 3. Extract the indicator data and standardize it
indicators = data.iloc[:, 1:]  # Assuming the first column is date, and the rest are the indicators
scaler = StandardScaler()
data_standardized = scaler.fit_transform(indicators)  # Standardize the indicator data

# 4. PCA Analysis
pca = PCA()
pca.fit(data_standardized)

# 5. Output the explained variance ratio for each principal component
explained_variance = pca.explained_variance_ratio_
print("Explained variance ratio:", explained_variance)

# 6. Output the principal component loadings (weights of each original feature)
loadings = pca.components_  # Get the loadings of each principal component
loadings_df = pd.DataFrame(loadings, columns=indicators.columns, index=[f'PC{i+1}' for i in range(loadings.shape[0])])
print("\nPrincipal Component Loadings (Weights of each original feature):")
print(loadings_df)

# 7. Calculate the weighted contributions of each feature to each principal component
weights = loadings * explained_variance.reshape(-1, 1)
weights_df = pd.DataFrame(weights, columns=indicators.columns, index=[f'PC{i+1}' for i in range(weights.shape[0])])

print("\nWeighted Contributions of Each Feature to Each Principal Component:")
print(weights_df)

# 8. Pearson Correlation Analysis
correlation_matrix = indicators.corr()  # Calculate the Pearson correlation matrix
print("\nPearson Correlation Matrix:")
print(correlation_matrix)

# 9. Visualize the correlation matrix
plt.figure(figsize=(14, 10))  # 增大图形尺寸
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f',
            annot_kws={"size": 14},  # 增大热力图中注释文字的大小
            linewidths=.5)  # 增加分隔线
plt.title("皮尔逊相关系数矩阵", fontsize=16)  # 增大标题字体
plt.xticks(rotation=45, ha='right', fontsize=14)  # 增大x轴标签字体并调整对齐
plt.yticks(rotation=0, fontsize=14)   # 增大y轴标签字体
plt.tight_layout()  # 调整布局
plt.show()

# 10. Generate the PCA score plot
scores = pca.transform(data_standardized)

# Visualize: First two principal components' score plot
plt.figure(figsize=(12, 8))
plt.scatter(scores[:, 0], scores[:, 1], alpha=0.7)
plt.xlabel("主成分 1", fontsize=14)  # 增大x轴标签字体
plt.ylabel("主成分 2", fontsize=14)  # 增大y轴标签字体
plt.title("PCA - 前两个主成分得分图", fontsize=16)  # 增大标题字体
plt.xticks(fontsize=12)  # 增大x轴刻度字体
plt.yticks(fontsize=12)  # 增大y轴刻度字体
plt.grid(True, linestyle='--', alpha=0.6)  # 添加网格线
plt.tight_layout()  # 调整布局
plt.show()

# 11. Variance Explained Plot: Show the contribution of each principal component
plt.figure(figsize=(12, 8))
plt.bar(range(1, len(explained_variance) + 1), explained_variance, color='skyblue')
plt.xlabel('主成分', fontsize=14)  # 增大x轴标签字体
plt.ylabel('解释方差比例', fontsize=14)  # 增大y轴标签字体
plt.title('各主成分的解释方差', fontsize=16)  # 增大标题字体
plt.xticks(fontsize=12)  # 增大x轴刻度字体
plt.yticks(fontsize=12)  # 增大y轴刻度字体
plt.grid(axis='y', linestyle='--', alpha=0.6)  # 添加y方向网格线
plt.tight_layout()  # 调整布局
plt.show()