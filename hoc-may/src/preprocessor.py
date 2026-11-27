from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
from src.data_loader import CATEGORICAL_FEATURES, NUMERICAL_FEATURES_BASE, SCORE_FEATURES

class DeltaGFeatureAdder(BaseEstimator, TransformerMixin):
    """
    Tùy chọn thêm đặc trưng Delta G = G2 - G1 cho Kịch bản 1
    """
    def __init__(self, add_delta_g=True):
        self.add_delta_g = add_delta_g
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        if not self.add_delta_g:
            return X
        X_df = X.copy()
        if 'G1' in X_df.columns and 'G2' in X_df.columns:
            X_df['delta_G'] = X_df['G2'] - X_df['G1']
        return X_df

def get_preprocessor(with_scores=True, scale_numeric=True, add_delta_g=False):
    """
    Tạo ColumnTransformer tiền xử lý chuẩn mực, không gây rò rỉ dữ liệu (data leakage)
    """
    cat_cols = list(CATEGORICAL_FEATURES)
    num_cols = list(NUMERICAL_FEATURES_BASE)
    
    if with_scores:
        num_cols += list(SCORE_FEATURES)
        if add_delta_g:
            num_cols.append('delta_G')
            
    num_transformer = StandardScaler() if scale_numeric else 'passthrough'
    cat_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ],
        remainder='drop'
    )
    
    if with_scores and add_delta_g:
        pipeline = Pipeline([
            ('delta_g_adder', DeltaGFeatureAdder(add_delta_g=True)),
            ('column_transform', preprocessor)
        ])
        return pipeline
        
    return preprocessor
