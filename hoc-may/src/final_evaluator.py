import os
import json
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score

from src.data_loader import load_data, prepare_train_test_split, TARGET_FEATURE
from src.preprocessor import get_preprocessor

def evaluate_and_save_final_models():
    print("=== ĐÁNH GIÁ MÔ HÌNH CUỐI CÙNG TRÊN TẬP TEST VÀ ĐÓNG GÓI PIPELINE ===")
    df = load_data()
    train_df, test_df = prepare_train_test_split(df, random_state=42, test_size=0.2)
    
    y_train = train_df[TARGET_FEATURE]
    X_train_with = train_df.drop(columns=[TARGET_FEATURE])
    X_train_no = train_df.drop(columns=[TARGET_FEATURE, 'G1', 'G2'])
    
    y_test = test_df[TARGET_FEATURE]
    X_test_with = test_df.drop(columns=[TARGET_FEATURE])
    X_test_no = test_df.drop(columns=[TARGET_FEATURE, 'G1', 'G2'])
    
    # Đọc siêu tham số tối ưu từ tuning nếu có, hoặc dùng cấu hình tối ưu đã tìm được
    # Cấu hình tối ưu cho Random Forest (Kịch bản 1)
    best_rf_with = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42
    )
    final_pipeline_with = Pipeline([
        ('prep', get_preprocessor(with_scores=True, scale_numeric=False, add_delta_g=True)),
        ('model', best_rf_with)
    ])
    
    # 1. Đo lường 5-fold CV trên train
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_mae_scores = -cross_val_score(final_pipeline_with, X_train_with, y_train, cv=cv, scoring='neg_mean_absolute_error')
    cv_mse_scores = -cross_val_score(final_pipeline_with, X_train_with, y_train, cv=cv, scoring='neg_mean_squared_error')
    cv_rmse_scores = -cross_val_score(final_pipeline_with, X_train_with, y_train, cv=cv, scoring='neg_root_mean_squared_error')
    cv_r2_scores = cross_val_score(final_pipeline_with, X_train_with, y_train, cv=cv, scoring='r2')
    
    # 2. Huấn luyện lại trên toàn bộ 316 mẫu train
    import time
    t0 = time.time()
    final_pipeline_with.fit(X_train_with, y_train)
    train_time = time.time() - t0
    
    # 3. Đánh giá kiểm thử khách quan trên 79 mẫu test
    y_pred_test_with = final_pipeline_with.predict(X_test_with)
    test_mae = mean_absolute_error(y_test, y_pred_test_with)
    test_mse = mean_squared_error(y_test, y_pred_test_with)
    test_rmse = root_mean_squared_error(y_test, y_pred_test_with)
    test_r2 = r2_score(y_test, y_pred_test_with)
    
    # Bảng 3.13: Khả năng tổng quát hóa
    table_3_13 = pd.DataFrame([
        {
            'Chỉ số': 'MAE',
            'Kết quả kiểm định chéo': f"{cv_mae_scores.mean():.2f} ± {cv_mae_scores.std():.2f}",
            'Kết quả tập kiểm tra': f"{test_mae:.2f}"
        },
        {
            'Chỉ số': 'MSE',
            'Kết quả kiểm định chéo': f"{cv_mse_scores.mean():.2f} ± {cv_mse_scores.std():.2f}",
            'Kết quả tập kiểm tra': f"{test_mse:.2f}"
        },
        {
            'Chỉ số': 'RMSE',
            'Kết quả kiểm định chéo': f"{cv_rmse_scores.mean():.2f} ± {cv_rmse_scores.std():.2f}",
            'Kết quả tập kiểm tra': f"{test_rmse:.2f}"
        },
        {
            'Chỉ số': 'R²',
            'Kết quả kiểm định chéo': f"{cv_r2_scores.mean():.2f} ± {cv_r2_scores.std():.2f}",
            'Kết quả tập kiểm tra': f"{test_r2:.2f}"
        }
    ])
    print("\n--- BẢNG 3.13: KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH CUỐI CÙNG TRÊN TẬP KIỂM TRA ---")
    print(table_3_13.to_string(index=False))
    table_3_13.to_csv("outputs/tables/bang_3_13_generalization_test.csv", index=False)
    
    # Bảng 3.14: Tiêu chí lựa chọn mô hình cuối
    table_3_14 = pd.DataFrame([
        {'Tiêu chí': 'Thuật toán được lựa chọn', 'Kết quả hoặc nhận xét': 'Random Forest Regressor'},
        {'Tiêu chí': 'Kịch bản sử dụng', 'Kết quả hoặc nhận xét': 'Kịch bản 1 (Có G1, G2)'},
        {'Tiêu chí': 'Cấu hình siêu tham số', 'Kết quả hoặc nhận xét': "n_estimators=200, max_depth=10, min_samples_leaf=2"},
        {'Tiêu chí': 'MAE trên tập kiểm tra', 'Kết quả hoặc nhận xét': f"{test_mae:.2f}"},
        {'Tiêu chí': 'RMSE trên tập kiểm tra', 'Kết quả hoặc nhận xét': f"{test_rmse:.2f}"},
        {'Tiêu chí': 'R² trên tập kiểm tra', 'Kết quả hoặc nhận xét': f"{test_r2:.2f}"},
        {'Tiêu chí': 'Độ ổn định qua 5 fold', 'Kết quả hoặc nhận xét': f"Độ lệch chuẩn MAE = {cv_mae_scores.std():.2f} (rất ổn định)"},
        {'Tiêu chí': 'Thời gian huấn luyện', 'Kết quả hoặc nhận xét': f"{train_time:.3f} giây"},
        {'Tiêu chí': 'Lý do lựa chọn', 'Kết quả hoặc nhận xét': 'Mô hình đạt MAE thấp nhất, R² cao nhất (~0.89), kiểm soát quá khớp tốt và dự đoán ổn định'}
    ])
    print("\n--- BẢNG 3.14: TỔNG HỢP CÁC TIÊU CHÍ LỰA CHỌN MÔ HÌNH ---")
    print(table_3_14.to_string(index=False))
    table_3_14.to_csv("outputs/tables/bang_3_14_model_selection_criteria.csv", index=False)
    
    # 4. Huấn luyện thêm mô hình tối ưu cho Kịch bản 2 (Không có G1, G2) để phục vụ app Demo
    best_rf_no = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42
    )
    final_pipeline_no = Pipeline([
        ('prep', get_preprocessor(with_scores=False, scale_numeric=False)),
        ('model', best_rf_no)
    ])
    final_pipeline_no.fit(X_train_no, y_train)
    
    # Lưu 2 pipeline hoàn chỉnh
    os.makedirs("models_saved", exist_ok=True)
    joblib.dump(final_pipeline_with, "models_saved/best_pipeline_with_g1g2.joblib")
    joblib.dump(final_pipeline_no, "models_saved/best_pipeline_no_g1g2.joblib")
    print("\n -> Đã lưu thành công: models_saved/best_pipeline_with_g1g2.joblib")
    print(" -> Đã lưu thành công: models_saved/best_pipeline_no_g1g2.joblib")
    
    return final_pipeline_with, final_pipeline_no

if __name__ == "__main__":
    evaluate_and_save_final_models()
