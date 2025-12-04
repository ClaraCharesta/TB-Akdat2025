from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import streamlit as st

def train_model(X_train, y_train, is_regression, n_estimators, max_depth, random_state, do_grid):
    if is_regression:
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)
    else:
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)
    if do_grid:
        param_grid = {'n_estimators': [50,100,n_estimators], 'max_depth': [None, 5, 10] if max_depth is None else [max_depth]}
        try:
            grid = GridSearchCV(model, param_grid, cv=3, n_jobs=-1, error_score='raise')
            grid.fit(X_train, y_train)
            model = grid.best_estimator_
        except Exception as e:
            st.warning(f"GridSearch gagal, pakai default model: {e}")
    model.fit(X_train, y_train)
    return model
