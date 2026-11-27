import numpy as np
import pandas as pd
import time
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, mean_squared_error, r2_score
from src.preprocessor import get_preprocessor
from src.visualizer import plot_figure_3_4_mae_comparison

def evaluate_models_cv(X, y, models, with_scores=True, n_splits=5, random_state=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = {}
    
    for name, model in models.items():
        # Pipeline: Preprocessing + Model
        scale_num = True if name == "Linear Regression" else False
        prep = get_preprocessor(with_scores=with_scores, scale_numeric=scale_num)
        pipe = Pipeline([
            ('preprocess', prep),
            ('model', model)
        ])
        
        fold_mae = []
        fold_rmse = []
        fold_mse = []
        fold_r2 = []
        train_times = []
        
        for train_idx, val_idx in kf.split(X, y):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            t0 = time.time()
            pipe.fit(X_tr, y_tr)
            train_times.append(time.time() - t0)
            
            y_pred = pipe.predict(X_val)
            
            fold_mae.append(mean_absolute_error(y_val, y_pred))
            fold_rmse.append(root_mean_squared_error(y_val, y_pred))
            fold_mse.append(mean_squared_error(y_val, y_pred))
            fold_r2.append(r2_score(y_val, y_pred))
            
        results[name] = {
            'mae_mean': float(np.mean(fold_mae)),
            'mae_std': float(np.std(fold_mae)),
            'rmse_mean': float(np.mean(fold_rmse)),
            'rmse_std': float(np.std(fold_rmse)),
            'mse_mean': float(np.mean(fold_mse)),
            'mse_std': float(np.std(fold_mse)),
            'r2_mean': float(np.mean(fold_r2)),
            'r2_std': float(np.std(fold_r2)),
            'train_time_mean': float(np.mean(train_times))
        }
        
    return results

def format_table_results(results_dict):
    rows = []
    for model_name, m in results_dict.items():
        rows.append({
            'Mô hình': model_name,
            'MAE (TB ± ĐLC)': f"{m['mae_mean']:.2f} ± {m['mae_std']:.2f}",
            'RMSE (TB ± ĐLC)': f"{m['rmse_mean']:.2f} ± {m['rmse_std']:.2f}",
            'R² (TB ± ĐLC)': f"{m['r2_mean']:.2f} ± {m['r2_std']:.2f}",
            'MSE (TB ± ĐLC)': f"{m['mse_mean']:.2f} ± {m['mse_std']:.2f}",
            'Thời gian (s)': f"{m['train_time_mean']:.4f}"
        })
    return pd.DataFrame(rows)
