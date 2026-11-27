import os
import json
import pandas as pd
from src.data_loader import load_data, get_descriptive_stats, get_data_quality_report
from src.visualizer import (
    plot_figure_3_1_histogram_g3,
    plot_figure_3_2_correlation_heatmap,
    plot_figure_3_3_scatter_g1_g2_g3
)

def run_eda():
    print("=== ĐANG THỰC HIỆN EDA VÀ PHÂN TÍCH DỮ LIỆU ===")
    df = load_data()
    print(f"Kích thước tập dữ liệu gốc: {df.shape[0]} dòng, {df.shape[1]} cột")
    
    # 1. Bảng 3.2: Thống kê mô tả
    desc_df = get_descriptive_stats(df)
    print("\n[BẢNG 3.2. THỐNG KÊ MÔ TẢ MỘT SỐ ĐẶC TRƯNG QUAN TRỌNG]")
    print(desc_df.to_string(index=False))
    desc_df.to_csv("outputs/tables/bang_3_2_descriptive_stats.csv", index=False)
    
    # 2. Bảng 3.3: Chất lượng dữ liệu
    quality_report = get_data_quality_report(df)
    print("\n[BẢNG 3.3. CHẤT LƯỢNG DỮ LIỆU]")
    for k, v in quality_report.items():
        print(f" - {k}: {v}")
    with open("outputs/tables/bang_3_3_data_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality_report, f, ensure_ascii=False, indent=2)
        
    # 3. Xuất các hình ảnh 3.1, 3.2, 3.3
    print("\nĐang xuất biểu đồ...")
    plot_figure_3_1_histogram_g3(df)
    print(" -> Xuất thành công Hình 3.1: outputs/figures/hinh_3_1_histogram_g3.png")
    
    plot_figure_3_2_correlation_heatmap(df)
    print(" -> Xuất thành công Hình 3.2: outputs/figures/hinh_3_2_correlation_heatmap.png")
    
    plot_figure_3_3_scatter_g1_g2_g3(df)
    print(" -> Xuất thành công Hình 3.3: outputs/figures/hinh_3_3_scatter_g1_g2_g3.png")
    
    print("\n=== HOÀN TẤT EDA ===")
    return desc_df, quality_report

if __name__ == "__main__":
    run_eda()
