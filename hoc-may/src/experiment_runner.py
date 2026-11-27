import json
import pandas as pd
from src.data_loader import load_data, prepare_train_test_split, TARGET_FEATURE
from src.models import get_base_models
from src.evaluate import evaluate_models_cv, format_table_results
from src.visualizer import plot_figure_3_4_mae_comparison

def run_base_experiments():
    print("=== ĐANG CHẠY THỰC NGHIỆM HUẤN LUYỆN 5 MÔ HÌNH VỚI 5-FOLD CV ===")
    df = load_data()
    train_df, test_df = prepare_train_test_split(df, random_state=42, test_size=0.2)
    print(f"Số lượng mẫu huấn luyện: {len(train_df)}, số lượng mẫu kiểm tra: {len(test_df)}")
    
    y_train = train_df[TARGET_FEATURE]
    X_train_with = train_df.drop(columns=[TARGET_FEATURE])
    X_train_no = train_df.drop(columns=[TARGET_FEATURE, 'G1', 'G2'])
    
    models = get_base_models(random_state=42)
    
    # Kịch bản 1: Có G1, G2
    print("\n[KỊCH BẢN 1: CÓ G1, G2]...")
    res_with = evaluate_models_cv(X_train_with, y_train, models, with_scores=True, n_splits=5, random_state=42)
    table_3_6 = format_table_results(res_with)
    print("\n--- BẢNG 3.6: KẾT QUẢ KIỂM ĐỊNH CHÉO 5-FOLD (CÓ G1, G2) ---")
    print(table_3_6[['Mô hình', 'MAE (TB ± ĐLC)', 'RMSE (TB ± ĐLC)', 'R² (TB ± ĐLC)']].to_string(index=False))
    table_3_6.to_csv("outputs/tables/bang_3_6_cv_with_g1g2.csv", index=False)
    
    # Kịch bản 2: Không có G1, G2
    print("\n[KỊCH BẢN 2: KHÔNG CÓ G1, G2]...")
    res_no = evaluate_models_cv(X_train_no, y_train, models, with_scores=False, n_splits=5, random_state=42)
    table_3_7 = format_table_results(res_no)
    print("\n--- BẢNG 3.7: KẾT QUẢ KIỂM ĐỊNH CHÉO 5-FOLD (KHÔNG CÓ G1, G2) ---")
    print(table_3_7[['Mô hình', 'MAE (TB ± ĐLC)', 'RMSE (TB ± ĐLC)', 'R² (TB ± ĐLC)']].to_string(index=False))
    table_3_7.to_csv("outputs/tables/bang_3_7_cv_no_g1g2.csv", index=False)
    
    # Lưu JSON kết quả
    with open("outputs/tables/cv_results_summary.json", "w", encoding="utf-8") as f:
        json.dump({"with_g1g2": res_with, "no_g1g2": res_no}, f, ensure_ascii=False, indent=2)
        
    # Vẽ Hình 3.4
    print("\nĐang vẽ Hình 3.4: Biểu đồ so sánh MAE giữa 2 kịch bản...")
    plot_figure_3_4_mae_comparison(res_with, res_no)
    print(" -> Xuất thành công Hình 3.4: outputs/figures/hinh_3_4_mae_comparison.png")
    
    print("\n=== HOÀN TẤT THỰC NGHIỆM CƠ SỞ ===")
    return res_with, res_no

if __name__ == "__main__":
    run_base_experiments()
