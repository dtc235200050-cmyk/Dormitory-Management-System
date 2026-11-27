from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

def get_base_models(random_state=42):
    return {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=random_state),
        "Random Forest Regressor": RandomForestRegressor(random_state=random_state),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=random_state)
    }

def get_param_grids():
    return {
        "Decision Tree": {
            "model__max_depth": [3, 5, 10, 15, None],
            "model__min_samples_leaf": [1, 2, 4, 8]
        },
        "Random Forest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [5, 10, 20, None],
            "model__min_samples_leaf": [1, 2, 4]
        },
        "Gradient Boosting": {
            "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [2, 3, 4]
        }
    }
