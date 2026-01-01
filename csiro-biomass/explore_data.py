import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

print("=" * 60)
print("数据集概览")
print("=" * 60)
print(f"训练集样本数: {len(train_df)}")
print(f"测试集样本数: {len(test_df)}")
print(f"训练集图片数: {train_df['sample_id'].str.split('__').str[0].nunique()}")
print(f"测试集图片数: {test_df['sample_id'].str.split('__').str[0].nunique()}")

print("\n" + "=" * 60)
print("目标变量统计")
print("=" * 60)
target_stats = train_df.groupby('target_name')['target'].describe()
print(target_stats)

print("\n" + "=" * 60)
print("目标变量缺失值")
print("=" * 60)
print(train_df.groupby('target_name')['target'].apply(lambda x: (x == 0).sum()))

print("\n" + "=" * 60)
print("类别变量分布")
print("=" * 60)
print("\nState分布:")
print(train_df['State'].value_counts())
print("\nSpecies分布:")
print(train_df['Species'].value_counts())

print("\n" + "=" * 60)
print("数值特征统计")
print("=" * 60)
print(train_df[['Pre_GSHH_NDVI', 'Height_Ave_cm']].describe())

print("\n" + "=" * 60)
print("采样日期分布")
print("=" * 60)
train_df['Sampling_Date'] = pd.to_datetime(train_df['Sampling_Date'])
train_df['Year'] = train_df['Sampling_Date'].dt.year
train_df['Month'] = train_df['Sampling_Date'].dt.month
print(f"年份分布: {train_df['Year'].value_counts().to_dict()}")
print(f"月份分布: {train_df['Month'].value_counts().sort_index().to_dict()}")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('目标变量分布', fontsize=16, fontweight='bold')

targets = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
for idx, target in enumerate(targets):
    ax = axes[idx // 3, idx % 3]
    data = train_df[train_df['target_name'] == target]['target']
    ax.hist(data, bins=50, edgecolor='black', alpha=0.7)
    ax.set_title(f'{target}', fontsize=12, fontweight='bold')
    ax.set_xlabel('值 (克)')
    ax.set_ylabel('频数')
    ax.grid(True, alpha=0.3)

axes[1, 2].axis('off')
plt.tight_layout()
plt.savefig('target_distributions.png', dpi=150, bbox_inches='tight')
print("\n目标变量分布图已保存为 target_distributions.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('数值特征分布', fontsize=16, fontweight='bold')

axes[0].hist(train_df['Pre_GSHH_NDVI'], bins=50, edgecolor='black', alpha=0.7, color='green')
axes[0].set_title('NDVI分布', fontsize=12, fontweight='bold')
axes[0].set_xlabel('NDVI值')
axes[0].set_ylabel('频数')
axes[0].grid(True, alpha=0.3)

axes[1].hist(train_df['Height_Ave_cm'], bins=50, edgecolor='black', alpha=0.7, color='orange')
axes[1].set_title('平均高度分布', fontsize=12, fontweight='bold')
axes[1].set_xlabel('高度 (cm)')
axes[1].set_ylabel('频数')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight')
print("特征分布图已保存为 feature_distributions.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('类别变量分布', fontsize=16, fontweight='bold')

state_counts = train_df['State'].value_counts()
axes[0].bar(range(len(state_counts)), state_counts.values, edgecolor='black', alpha=0.7)
axes[0].set_xticks(range(len(state_counts)))
axes[0].set_xticklabels(state_counts.index, rotation=45)
axes[0].set_title('州分布', fontsize=12, fontweight='bold')
axes[0].set_ylabel('样本数')
axes[0].grid(True, alpha=0.3, axis='y')

species_counts = train_df['Species'].value_counts().head(10)
axes[1].barh(range(len(species_counts)), species_counts.values, edgecolor='black', alpha=0.7)
axes[1].set_yticks(range(len(species_counts)))
axes[1].set_yticklabels(species_counts.index)
axes[1].set_title('物种分布 (Top 10)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('样本数')
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('categorical_distributions.png', dpi=150, bbox_inches='tight')
print("类别变量分布图已保存为 categorical_distributions.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('特征与目标变量的关系', fontsize=16, fontweight='bold')

for idx, target in enumerate(['Dry_Total_g', 'GDM_g']):
    ax = axes[idx]
    data = train_df[train_df['target_name'] == target]
    scatter = ax.scatter(data['Pre_GSHH_NDVI'], data['target'], 
                        c=data['Height_Ave_cm'], cmap='viridis', alpha=0.6, s=20)
    ax.set_xlabel('NDVI')
    ax.set_ylabel(f'{target} (克)')
    ax.set_title(f'NDVI vs {target}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='高度 (cm)')

plt.tight_layout()
plt.savefig('feature_target_relationship.png', dpi=150, bbox_inches='tight')
print("特征与目标变量关系图已保存为 feature_target_relationship.png")

print("\n" + "=" * 60)
print("相关性分析")
print("=" * 60)
corr_data = train_df.pivot(index='sample_id', columns='target_name', values='target').reset_index()
corr_data = corr_data.merge(train_df[['sample_id', 'Pre_GSHH_NDVI', 'Height_Ave_cm']].drop_duplicates(), 
                            on='sample_id', how='left')
correlation_matrix = corr_data[['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g', 
                                'Pre_GSHH_NDVI', 'Height_Ave_cm']].corr()
print(correlation_matrix)

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            fmt='.2f', square=True, linewidths=1)
plt.title('特征相关性热图', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
print("相关性热图已保存为 correlation_heatmap.png")

print("\n" + "=" * 60)
print("数据探索完成")
print("=" * 60)
