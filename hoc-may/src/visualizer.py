import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#eeeeee'
plt.rcParams['grid.linestyle'] = '--'

def ensure_dir(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_figure_3_1_histogram_g3(df, save_path="outputs/figures/hinh_3_1_histogram_g3.png"):
    ensure_dir(save_path)
    plt.figure(figsize=(8, 5))
    sns.histplot(df['G3'], bins=21, kde=True, color='#2b5c8f', edgecolor='black', alpha=0.7)
    plt.axvline(df['G3'].mean(), color='#e74c3c', linestyle='dashed', linewidth=1.5, label=f'Trung bình: {df["G3"].mean():.2f}')
    plt.axvline(df['G3'].median(), color='#27ae60', linestyle='dotted', linewidth=1.5, label=f'Trung vị: {df["G3"].median():.2f}')
    plt.title('Hình 3.1. Phân bố điểm cuối kỳ G3 trong bộ dữ liệu môn Toán', fontsize=12, pad=12, fontweight='bold')
    plt.xlabel('Điểm G3 (thang điểm 0 - 20)', fontsize=11)
    plt.ylabel('Số lượng học sinh', fontsize=11)
    plt.xlim(0, 20)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_figure_3_2_correlation_heatmap(df, save_path="outputs/figures/hinh_3_2_correlation_heatmap.png"):
    ensure_dir(save_path)
    num_cols = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 
                'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G1', 'G2', 'G3']
    corr = df[num_cols].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='Blues', cbar=True, square=True,
                linewidths=0.5, linecolor='#dddddd', annot_kws={"size": 9})
    plt.title('Hình 3.2. Ma trận hệ số tương quan Pearson giữa các đặc trưng số và G3', fontsize=13, pad=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_figure_3_3_scatter_g1_g2_g3(df, save_path="outputs/figures/hinh_3_3_scatter_g1_g2_g3.png"):
    ensure_dir(save_path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # G1 vs G3
    sns.regplot(data=df, x='G1', y='G3', ax=axes[0], color='#2980b9', 
                scatter_kws={'alpha':0.6, 'color':'#1f77b4'}, line_kws={'color':'#e74c3c', 'linewidth':2})
    axes[0].set_title('Tương quan giữa G1 và G3 (r = {:.2f})'.format(df['G1'].corr(df['G3'])), fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Điểm đánh giá giai đoạn 1 (G1)', fontsize=10)
    axes[0].set_ylabel('Điểm cuối kỳ (G3)', fontsize=10)
    axes[0].set_xlim(-0.5, 20.5)
    axes[0].set_ylim(-0.5, 20.5)
    axes[0].grid(True)
    
    # G2 vs G3
    sns.regplot(data=df, x='G2', y='G3', ax=axes[1], color='#27ae60',
                scatter_kws={'alpha':0.6, 'color':'#2ca02c'}, line_kws={'color':'#e74c3c', 'linewidth':2})
    axes[1].set_title('Tương quan giữa G2 và G3 (r = {:.2f})'.format(df['G2'].corr(df['G3'])), fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Điểm đánh giá giai đoạn 2 (G2)', fontsize=10)
    axes[1].set_ylabel('Điểm cuối kỳ (G3)', fontsize=10)
    axes[1].set_xlim(-0.5, 20.5)
    axes[1].set_ylim(-0.5, 20.5)
    axes[1].grid(True)
    
    plt.suptitle('Hình 3.3. Mối quan hệ giữa điểm các giai đoạn trước (G1, G2) và điểm cuối kỳ (G3)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_figure_3_4_mae_comparison(results_with_g1g2, results_no_g1g2, save_path="outputs/figures/hinh_3_4_mae_comparison.png"):
    ensure_dir(save_path)
    models = list(results_with_g1g2.keys())
    mae_with = [results_with_g1g2[m]['mae_mean'] for m in models]
    mae_no = [results_no_g1g2[m]['mae_mean'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    plt.figure(figsize=(10, 5.5))
    rects1 = plt.bar(x - width/2, mae_with, width, label='Kịch bản 1: Có G1, G2', color='#1f77b4', edgecolor='black', alpha=0.85)
    rects2 = plt.bar(x + width/2, mae_no, width, label='Kịch bản 2: Không có G1, G2', color='#ff7f0e', edgecolor='black', alpha=0.85)
    
    for r in rects1:
        h = r.get_height()
        plt.annotate(f'{h:.2f}', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
    for r in rects2:
        h = r.get_height()
        plt.annotate(f'{h:.2f}', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
        
    plt.ylabel('Sai số tuyệt đối trung bình (MAE)', fontsize=11)
    plt.title('Hình 3.4. So sánh MAE của các mô hình hồi quy trong 2 kịch bản', fontsize=12, pad=12, fontweight='bold')
    plt.xticks(x, models, rotation=15, ha='right', fontsize=10)
    plt.legend(frameon=True)
    plt.grid(True, axis='y')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_figure_3_5_actual_vs_predicted(y_true, y_pred, save_path="outputs/figures/hinh_3_5_actual_vs_predicted.png"):
    ensure_dir(save_path)
    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, y_pred, color='#2b5c8f', alpha=0.65, edgecolors='black', linewidth=0.5, label='Mẫu dự đoán')
    plt.plot([0, 20], [0, 20], color='#e74c3c', linestyle='--', linewidth=2, label='Đường chuẩn y = ŷ')
    plt.title('Hình 3.5. So sánh điểm G3 thực tế và điểm G3 dự đoán', fontsize=12, pad=12, fontweight='bold')
    plt.xlabel('Điểm G3 thực tế', fontsize=11)
    plt.ylabel('Điểm G3 dự đoán', fontsize=11)
    plt.xlim(-0.5, 20.5)
    plt.ylim(-0.5, 20.5)
    plt.legend(frameon=True)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_figure_3_6_residual_distribution(residuals, save_path="outputs/figures/hinh_3_6_residual_distribution.png"):
    ensure_dir(save_path)
    plt.figure(figsize=(8, 5))
    sns.histplot(residuals, bins=25, kde=True, color='#8e44ad', edgecolor='black', alpha=0.7)
    plt.axvline(0, color='#e74c3c', linestyle='--', linewidth=1.5, label='Phần dư = 0')
    plt.axvline(np.mean(residuals), color='#27ae60', linestyle=':', linewidth=1.5, label=f'TB phần dư: {np.mean(residuals):.2f}')
    plt.title('Hình 3.6. Phân bố phần dư (Residuals = y - ŷ) của mô hình hồi quy', fontsize=12, pad=12, fontweight='bold')
    plt.xlabel('Phần dư (e_i = y_i - ŷ_i)', fontsize=11)
    plt.ylabel('Tần số', fontsize=11)
    plt.legend(frameon=True)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_figure_3_7_learning_curve(train_sizes, train_scores, val_scores, save_path="outputs/figures/hinh_3_7_learning_curve.png"):
    ensure_dir(save_path)
    train_mean = -np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = -np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    plt.figure(figsize=(8, 5.5))
    plt.plot(train_sizes, train_mean, 'o-', color='#1f77b4', label='MAE Huấn luyện')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color='#1f77b4')
    
    plt.plot(train_sizes, val_mean, 's-', color='#ff7f0e', label='MAE Kiểm định (5-Fold CV)')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color='#ff7f0e')
    
    plt.title('Hình 3.7. Đường cong học tập (Learning Curve) của mô hình ban đầu', fontsize=12, pad=12, fontweight='bold')
    plt.xlabel('Số lượng mẫu huấn luyện', fontsize=11)
    plt.ylabel('Sai số MAE (điểm G3)', fontsize=11)
    plt.legend(frameon=True)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_figure_3_8_ablation_mae(steps_names, mae_values, save_path="outputs/figures/hinh_3_8_ablation_mae.png"):
    ensure_dir(save_path)
    plt.figure(figsize=(9, 5))
    colors = ['#34495e', '#2980b9', '#27ae60', '#f39c12', '#16a085']
    bars = plt.bar(steps_names, mae_values, color=colors[:len(steps_names)], edgecolor='black', alpha=0.85, width=0.55)
    
    for bar in bars:
        h = bar.get_height()
        plt.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
        
    plt.ylabel('MAE Kiểm định chéo (CV)', fontsize=11)
    plt.title('Hình 3.8. So sánh MAE qua các giai đoạn cải tiến mô hình', fontsize=12, pad=12, fontweight='bold')
    plt.xticks(rotation=20, ha='right', fontsize=9.5)
    plt.grid(True, axis='y')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
