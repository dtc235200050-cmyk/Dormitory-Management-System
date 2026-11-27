import os
import pandas as pd
from sklearn.model_selection import train_test_split

CATEGORICAL_FEATURES = [
    'school', 'sex', 'address', 'famsize', 'Pstatus',
    'Mjob', 'Fjob', 'reason', 'guardian', 'schoolsup',
    'famsup', 'paid', 'activities', 'nursery', 'higher',
    'internet', 'romantic'
]

NUMERICAL_FEATURES_BASE = [
    'age', 'Medu', 'Fedu', 'traveltime', 'studytime',
    'failures', 'famrel', 'freetime', 'goout', 'Dalc',
    'Walc', 'health', 'absences'
]

SCORE_FEATURES = ['G1', 'G2']
TARGET_FEATURE = 'G3'

def load_data(data_path="data/student-mat.csv"):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Tệp dữ liệu không tồn tại: {data_path}")
    df = pd.read_csv(data_path, sep=';')
    return df

def get_descriptive_stats(df):
    target_cols = ['G1', 'G2', 'G3', 'studytime', 'absences', 'failures']
    stats = []
    for col in target_cols:
        s = df[col]
        stats.append({
            'feature': col,
            'min': float(s.min()),
            'mean': round(float(s.mean()), 2),
            'median': float(s.median()),
            'std': round(float(s.std()), 2),
            'max': float(s.max())
        })
    return pd.DataFrame(stats)

def get_data_quality_report(df):
    missing_count = int(df.isnull().sum().sum())
    dup_count = int(df.duplicated().sum())
    anomalies = []
    if (df['G3'] < 0).any() or (df['G3'] > 20).any():
        anomalies.append("G3 ngoài khoảng 0-20")
    if (df['age'] < 10).any() or (df['age'] > 30).any():
        anomalies.append("Tuổi bất thường")
    
    report = {
        'total_records': len(df),
        'total_features': len(df.columns),
        'missing_values': missing_count,
        'missing_percentage': round(missing_count / (len(df) * len(df.columns)) * 100, 2),
        'duplicated_records': dup_count,
        'anomalies': ", ".join(anomalies) if anomalies else "Không phát hiện giá trị ngoài miền hợp lệ",
        'categorical_count': len(CATEGORICAL_FEATURES),
        'numerical_count': len(NUMERICAL_FEATURES_BASE) + len(SCORE_FEATURES) + 1
    }
    return report

def prepare_train_test_split(df, random_state=42, test_size=0.2):
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)
    return train_df.copy(), test_df.copy()
