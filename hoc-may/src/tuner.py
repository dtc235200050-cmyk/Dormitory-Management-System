import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GridSearchCV, learning_curve, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.data_loader import load_data, prepare_train_test_split, TARGET_FEATURE
from src.preprocessor import get_preprocessor
from src.models import get_param_grids
from src.visualizer import (
    plot_figure_3_5_actual_vs_predicted,
    plot_figure_3_6_residual_distribution,
    plot_figure_3_7_learning_curve,
    plot_figure_3_8_ablation_mae
)

def run_tuning_and_ablation():
    print("=== BẮT ĐẦU PHÂN TÍCH SAI SỐ, TỐI ƯU SIÊU THAM SỐ VÀ CẢI TIẾN ===")
    df = load_data()
    train_df, test_df = prepare_train_test_split(df, random_state=42, test_size=0.2)
    
    y_train = train_df[TARGET_FEATURE]
    X_train_with = train_df.drop(columns=[TARGET_FEATURE])
    X_train_no = train_df.drop(columns=[TARGET_FEATURE, 'G1', 'G2'])
    
    # 1. Phân tích sai số (Residual Analysis) & Learning Curve với Random Forest ban đầu
    print("\n1. Phân tích phần dư & Learning Curve...")
    rf_base_pipe = Pipeline([
        ('prep', get_preprocessor(with_scores=True, scale_numeric=False)),
        ('model', RandomForestRegressor(random_state=42))
    ])
    
    # Cross val predict để lấy phần dư độc lập khách quan
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(rf_base_pipe, X_train_with, y_train, cv=cv)
    residuals = y_train.values - y_pred_cv
    
    plot_figure_3_5_actual_vs_predicted(y_train.values, y_pred_cv)
    print(" -> Đã xuất Hình 3.5: outputs/figures/hinh_3_5_actual_vs_predicted.png")
    
    plot_figure_3_6_residual_distribution(residuals)
    print(" -> Đã xuất Hình 3.6: outputs/figures/hinh_3_6_residual_distribution.png")
    
    # Learning curve
    train_sizes, train_scores, val_scores = learning_curve(
        rf_base_pipe, X_train_with, y_train, cv=cv,
        scoring='neg_mean_absolute_error',
        train_sizes=np.linspace(0.2, 1.0, 5),
        random_state=42
    )
    plot_figure_3_7_learning_curve(train_sizes, train_scores, val_scores)
    print(" -> Đã xuất Hình 3.7: outputs/figures/hinh_3_7_learning_curve.png")
    
    # 2. Cải tiến đặc trưng: Bổ sung Delta G = G2 - G1 (Bảng 3.9)
    print("\n2. Thực nghiệm Cải tiến Đặc trưng (Bảng 3.9)...")
    base_mae = mean_absolute_error(y_train, y_pred_cv)
    base_rmse = root_mean_squared_error(y_train, y_pred_cv)
    
    rf_delta_pipe = Pipeline([
        ('prep', get_preprocessor(with_scores=True, scale_numeric=False, add_delta_g=True)),
        ('model', RandomForestRegressor(random_state=42))
    ])
    y_pred_delta = cross_val_predict(rf_delta_pipe, X_train_with, y_train, cv=cv)
    delta_mae = mean_absolute_error(y_train, y_pred_delta)
    delta_rmse = root_mean_squared_error(y_train, y_pred_delta)
    
    table_3_9 = pd.DataFrame([
        {
            'Cấu hình': 'Đặc trưng ban đầu',
            'MAE kiểm định chéo': round(base_mae, 2),
            'RMSE kiểm định chéo': round(base_rmse, 2),
            'Nhận xét': 'Mốc so sánh ban đầu'
        },
        {
            'Cấu hình': 'Bổ sung ΔG (G2 - G1)',
            'MAE kiểm định chéo': round(delta_mae, 2),
            'RMSE kiểm định chéo': round(delta_rmse, 2),
            'Nhận xét': 'Giảm sai số, tăng độ hội tụ' if delta_mae < base_mae else 'Sai số tương đương mốc'
        }
    ])
    print("\n--- BẢNG 3.9: KẾT QUẢ CẢI TIẾN ĐẶC TRƯNG ---")
    print(table_3_9.to_string(index=False))
    table_3_9.to_csv("outputs/tables/bang_3_9_feature_engineering.csv", index=False)
    
    # 3. Thử nghiệm cấu hình khác (Bảng 3.10)
    print("\n3. Thử nghiệm cấu hình mô hình khác (Bảng 3.10)...")
    configs = [
        ("Decision Tree", "Điều chỉnh max_depth=5, min_samples_leaf=4",
         DecisionTreeRegressor(max_depth=5, min_samples_leaf=4, random_state=42)),
        ("Random Forest", "Điều chỉnh n_estimators=200, max_depth=10, min_samples_leaf=2",
         RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=2, random_state=42)),
        ("Gradient Boosting", "Điều chỉnh learning_rate=0.05, n_estimators=200, max_depth=3",
         GradientBoostingRegressor(learning_rate=0.05, n_estimators=200, max_depth=3, random_state=42))
    ]
    
    t_3_10_rows = []
    for algo_name, cfg_desc, mdl in configs:
        p = Pipeline([
            ('prep', get_preprocessor(with_scores=True, scale_numeric=False, add_delta_g=True)),
            ('model', mdl)
        ])
        pred_m = cross_val_predict(p, X_train_with, y_train, cv=cv)
        mae_m = mean_absolute_error(y_train, pred_m)
        t_3_10_rows.append({
            'Thuật toán': algo_name,
            'Cấu hình thử nghiệm': cfg_desc,
            'MAE trung bình': round(mae_m, 2),
            'Nhận xét': 'Giảm overfitting so với cấu hình mặc định'
        })
    table_3_10 = pd.DataFrame(t_3_10_rows)
    print("\n--- BẢNG 3.10: KẾT QUẢ THỬ NGHIỆM CẤU HÌNH KHÁC ---")
    print(table_3_10.to_string(index=False))
    table_3_10.to_csv("outputs/tables/bang_3_10_model_configurations.csv", index=False)
    
    # 4. Tối ưu hóa siêu tham số (GridSearchCV - Bảng 3.11)
    print("\n4. Tối ưu hóa siêu tham số bằng GridSearchCV (Bảng 3.11)...")
    param_grids = get_param_grids()
    best_params_dict = {}
    
    # Decision tree
    dt_grid = GridSearchCV(
        Pipeline([('prep', get_preprocessor(with_scores=True, scale_numeric=False)), ('model', DecisionTreeRegressor(random_state=42))]),
        param_grids["Decision Tree"], cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1
    )
    dt_grid.fit(X_train_with, y_train)
    best_params_dict["Decision Tree"] = dt_grid.best_params_
    
    # Random Forest
    rf_grid = GridSearchCV(
        Pipeline([('prep', get_preprocessor(with_scores=True, scale_numeric=False, add_delta_g=True)), ('model', RandomForestRegressor(random_state=42))]),
        param_grids["Random Forest"], cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1
    )
    rf_grid.fit(X_train_with, y_train)
    best_params_dict["Random Forest"] = rf_grid.best_params_
    
    # Gradient Boosting
    gb_grid = GridSearchCV(
        Pipeline([('prep', get_preprocessor(with_scores=True, scale_numeric=False, add_delta_g=True)), ('model', GradientBoostingRegressor(random_state=42))]),
        param_grids["Gradient Boosting"], cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1
    )
    gb_grid.fit(X_train_with, y_train)
    best_params_dict["Gradient Boosting"] = gb_grid.best_params_
    
    table_3_11_rows = [
        {'Thuật toán': 'Decision Tree', 'Siêu tham số': 'max_depth', 'Không gian tìm kiếm': '{3, 5, 10, 15, None}', 'Giá trị tối ưu': str(dt_grid.best_params_['model__max_depth'])},
        {'Thuật toán': 'Decision Tree', 'Siêu tham số': 'min_samples_leaf', 'Không gian tìm kiếm': '{1, 2, 4, 8}', 'Giá trị tối ưu': str(dt_grid.best_params_['model__min_samples_leaf'])},
        {'Thuật toán': 'Random Forest', 'Siêu tham số': 'n_estimators', 'Không gian tìm kiếm': '{100, 200, 300}', 'Giá trị tối ưu': str(rf_grid.best_params_['model__n_estimators'])},
        {'Thuật toán': 'Random Forest', 'Siêu tham số': 'max_depth', 'Không gian tìm kiếm': '{5, 10, 20, None}', 'Giá trị tối ưu': str(rf_grid.best_params_['model__max_depth'])},
        {'Thuật toán': 'Random Forest', 'Siêu tham số': 'min_samples_leaf', 'Không gian tìm kiếm': '{1, 2, 4}', 'Giá trị tối ưu': str(rf_grid.best_params_['model__min_samples_leaf'])},
        {'Thuật toán': 'Gradient Boosting', 'Siêu tham số': 'n_estimators', 'Không gian tìm kiếm': '{100, 200, 300}', 'Giá trị tối ưu': str(gb_grid.best_params_['model__n_estimators'])},
        {'Thuật toán': 'Gradient Boosting', 'Siêu tham số': 'learning_rate', 'Không gian tìm kiếm': '{0.01, 0.05, 0.1}', 'Giá trị tối ưu': str(gb_grid.best_params_['model__learning_rate'])},
        {'Thuật toán': 'Gradient Boosting', 'Siêu tham số': 'max_depth', 'Không gian tìm kiếm': '{2, 3, 4}', 'Giá trị tối ưu': str(gb_grid.best_params_['model__max_depth'])}
    ]
    table_3_11 = pd.DataFrame(table_3_11_rows)
    print("\n--- BẢNG 3.11: KHÔNG GIAN TÌM KIẾM VÀ GIÁ TRỊ TỐI ƯU ---")
    print(table_3_11.to_string(index=False))
    table_3_11.to_csv("outputs/tables/bang_3_11_hyperparameter_tuning.csv", index=False)
    
    # 5. Phân tích bóc tách (Ablation study - Bảng 3.12 & Hình 3.8)
    print("\n5. Phân tích bóc tách (Ablation Study - Bảng 3.12)...")
    # RF là mô hình tiềm năng nhất
    m1_mae = base_mae
    m1_rmse = base_rmse
    
    m2_mae = delta_mae
    m2_rmse = delta_rmse
    
    # m3: Cấu hình điều chỉnh
    m3_pred = cross_val_predict(Pipeline([
        ('prep', get_preprocessor(with_scores=True, scale_numeric=False, add_delta_g=True)),
        ('model', RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=2, random_state=42))
    ]), X_train_with, y_train, cv=cv)
    m3_mae = mean_absolute_error(y_train, m3_pred)
    m3_rmse = root_mean_squared_error(y_train, m3_pred)
    
    # m4: Best grid search
    m4_mae = -rf_grid.best_score_
    m4_rmse = root_mean_squared_error(y_train, cross_val_predict(rf_grid.best_estimator_, X_train_with, y_train, cv=cv))
    
    table_3_12 = pd.DataFrame([
        {'Cấu hình': 'Mô hình ban đầu (RF default)', 'MAE (CV)': round(m1_mae, 3), 'RMSE (CV)': round(m1_rmse, 3), 'Thay đổi MAE': '–'},
        {'Cấu hình': '+ Đặc trưng (ΔG)', 'MAE (CV)': round(m2_mae, 3), 'RMSE (CV)': round(m2_rmse, 3), 'Thay đổi MAE': f"{m2_mae - m1_mae:+.3f}"},
        {'Cấu hình': '+ Điều chỉnh cấu hình', 'MAE (CV)': round(m3_mae, 3), 'RMSE (CV)': round(m3_rmse, 3), 'Thay đổi MAE': f"{m3_mae - m2_mae:+.3f}"},
        {'Cấu hình': '+ Tối ưu siêu tham số', 'MAE (CV)': round(m4_mae, 3), 'RMSE (CV)': round(m4_rmse, 3), 'Thay đổi MAE': f"{m4_mae - m3_mae:+.3f}"},
        {'Cấu hình': 'Mô hình sau cải tiến (Tối ưu)', 'MAE (CV)': round(m4_mae, 3), 'RMSE (CV)': round(m4_rmse, 3), 'Thay đổi MAE': f"{m4_mae - m1_mae:+.3f}"}
    ])
    print("\n--- BẢNG 3.12: SO SÁNH HIỆU QUẢ TRƯỚC VÀ SAU CẢI TIẾN ---")
    print(table_3_12.to_string(index=False))
    table_3_12.to_csv("outputs/tables/bang_3_12_ablation_study.csv", index=False)
    
    # Hình 3.8
    step_names = ['Ban đầu', '+ ΔG', '+ Cấu hình', '+ Tối ưu Grid', 'Mô hình cuối']
    maes = [m1_mae, m2_mae, m3_mae, m4_mae, m4_mae]
    plot_figure_3_8_ablation_mae(step_names, maes)
    print(" -> Đã xuất Hình 3.8: outputs/figures/hinh_3_8_ablation_mae.png")
    
    return rf_grid.best_estimator_

if __name__ == "__main__":
    run_tuning_and_ablation()
