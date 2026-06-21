import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from sklearn.linear_model import ElasticNet
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_and_preprocess(csv_path: str = "data/listings_processed.csv"):
    model_df = pd.read_csv(csv_path)

    cat_features = ["room_type", "property_type", "neighbourhood_cleansed", "host_response_time"]
    model_df_encoded = pd.get_dummies(model_df, columns=cat_features, drop_first=True, dtype=int)

    X = model_df_encoded.drop(columns=["price", "log_price"])
    y = model_df_encoded["log_price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    poly_cols = [
        "accommodates", "bedrooms", "beds", "bathrooms",
        "number_of_reviews", "reviews_per_month", "amenity_count",
        "review_scores_rating", "availability_365", "minimum_nights",
    ]
    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    poly_train = poly.fit_transform(X_train[poly_cols])
    poly_test = poly.transform(X_test[poly_cols])
    poly_names = poly.get_feature_names_out(poly_cols)

    X_train = pd.concat([
        X_train.drop(columns=poly_cols).reset_index(drop=True),
        pd.DataFrame(poly_train, columns=poly_names),
    ], axis=1)
    X_test = pd.concat([
        X_test.drop(columns=poly_cols).reset_index(drop=True),
        pd.DataFrame(poly_test, columns=poly_names),
    ], axis=1)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Loaded {csv_path}. Features: {X_train_scaled.shape[1]}, Train: {X_train_scaled.shape[0]}, Test: {X_test_scaled.shape[0]}")
    return X_train_scaled, X_test_scaled, y_train.values, y_test.values


def run_elasticnet_search(X_train, y_train, n_trials: int = 100) -> dict:
    def objective(trial):
        alpha = trial.suggest_float("alpha", 1e-5, 1.0, log=True)
        l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
    study.enqueue_trial({"alpha": 0.00136, "l1_ratio": 1.0})
    study.enqueue_trial({"alpha": 0.001,   "l1_ratio": 0.9})
    study.enqueue_trial({"alpha": 0.005,   "l1_ratio": 0.5})

    start = time.time()
    print(f"\nElasticNet Optuna search: {n_trials} trials, 5-fold CV")
    print("-" * 50)

    for i in range(n_trials):
        study.optimize(objective, n_trials=1)
        if (i + 1) % 20 == 0 or i == 0:
            elapsed = time.time() - start
            eta = (elapsed / (i + 1)) * (n_trials - i - 1)
            print(f"  Trial {i+1:3d}/{n_trials} | Best CV R²: {study.best_value:.4f} | "
                  f"Elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s")

    print(f"\nDone in {time.time() - start:.0f}s")
    print(f"Best CV R²: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")
    return study.best_params


def run_xgboost_search(X_train, y_train, n_trials: int = 75) -> dict:
    def objective(trial):
        params = {
            "max_depth":          trial.suggest_categorical("max_depth", [4, 5, 6, 7, 8]),
            "learning_rate":      trial.suggest_categorical("learning_rate", [0.01, 0.02, 0.03, 0.05]),
            "subsample":          trial.suggest_categorical("subsample", [0.7, 0.8, 0.85, 0.9, 1.0]),
            "colsample_bytree":   trial.suggest_categorical("colsample_bytree", [0.4, 0.5, 0.6, 0.7, 0.8]),
            "colsample_bylevel":  trial.suggest_categorical("colsample_bylevel", [0.7, 0.8, 0.9, 1.0]),
            "min_child_weight":   trial.suggest_categorical("min_child_weight", [1, 3, 5, 7, 10]),
            "gamma":              trial.suggest_categorical("gamma", [0.0, 0.1, 0.3, 0.5, 1.0]),
            "reg_alpha":          trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda":         trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        scores = []
        for tr_idx, va_idx in kf.split(X_train):
            model = XGBRegressor(
                **params,
                n_estimators=5000,
                early_stopping_rounds=50,
                objective="reg:squarederror",
                tree_method="hist",
                random_state=42,
                n_jobs=-1,
                verbosity=0,
            )
            model.fit(
                X_train[tr_idx], y_train[tr_idx],
                eval_set=[(X_train[va_idx], y_train[va_idx])],
                verbose=False,
            )
            scores.append(r2_score(y_train[va_idx], model.predict(X_train[va_idx])))
            trial.set_user_attr(f"best_iter_fold_{len(scores)}", model.best_iteration)
        return np.mean(scores)

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
    study.enqueue_trial({
        "max_depth": 5, "learning_rate": 0.02,
        "subsample": 0.85, "colsample_bytree": 0.5, "colsample_bylevel": 0.9,
        "min_child_weight": 5, "gamma": 0.3, "reg_alpha": 0.001, "reg_lambda": 0.5,
    })
    study.enqueue_trial({
        "max_depth": 6, "learning_rate": 0.03,
        "subsample": 0.8, "colsample_bytree": 0.6, "colsample_bylevel": 0.8,
        "min_child_weight": 3, "gamma": 0.1, "reg_alpha": 0.01, "reg_lambda": 1.0,
    })
    study.enqueue_trial({
        "max_depth": 7, "learning_rate": 0.01,
        "subsample": 0.9, "colsample_bytree": 0.7, "colsample_bylevel": 1.0,
        "min_child_weight": 1, "gamma": 0.0, "reg_alpha": 0.1, "reg_lambda": 2.0,
    })

    start = time.time()
    print(f"\nXGBoost Optuna search: {n_trials} trials, 5-fold CV with early stopping")
    print("-" * 50)

    for i in range(n_trials):
        study.optimize(objective, n_trials=1)
        if (i + 1) % 5 == 0 or i == 0:
            elapsed = time.time() - start
            eta = (elapsed / (i + 1)) * (n_trials - i - 1)
            print(f"  Trial {i+1:3d}/{n_trials} | Best CV R²: {study.best_value:.4f} | "
                  f"Elapsed: {elapsed/60:.1f}m | ETA: {eta/60:.1f}m")

    print(f"\nDone in {(time.time() - start)/60:.1f} minutes")
    print(f"Best CV R²: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    bp = study.best_params.copy()
    final_model = XGBRegressor(
        **bp,
        n_estimators=5000,
        early_stopping_rounds=50,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    n = len(X_train)
    split = int(n * 0.9)
    final_model.fit(
        X_train[:split], y_train[:split],
        eval_set=[(X_train[split:], y_train[split:])],
        verbose=False,
    )
    n_estimators = final_model.best_iteration + 1
    print(f"Final n_estimators (early stopped on 10% holdout): {n_estimators}")
    bp["n_estimators"] = n_estimators
    return bp


def main():
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search for ElasticNet and XGBoost")
    parser.add_argument("--csv", default="data/listings_processed.csv", help="Path to processed CSV")
    parser.add_argument("--output", default="best_params.json", help="Output JSON path")
    parser.add_argument("--en-trials", type=int, default=100, help="ElasticNet Optuna trials")
    parser.add_argument("--xgb-trials", type=int, default=75, help="XGBoost Optuna trials")
    parser.add_argument("--skip-en", action="store_true", help="Skip ElasticNet search")
    parser.add_argument("--skip-xgb", action="store_true", help="Skip XGBoost search")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_and_preprocess(args.csv)

    try:
        with open(args.output) as f:
            best_params = json.load(f)
        print(f"Loaded existing {args.output}")
    except FileNotFoundError:
        best_params = {}

    if not args.skip_en:
        en_params = run_elasticnet_search(X_train, y_train, n_trials=args.en_trials)
        best_params["elasticnet"] = en_params
    else:
        print("Skipping ElasticNet search (--skip-en)")

    if not args.skip_xgb:
        xgb_params = run_xgboost_search(X_train, y_train, n_trials=args.xgb_trials)
        best_params["xgboost"] = xgb_params
    else:
        print("Skipping XGBoost search (--skip-xgb)")

    with open(args.output, "w") as f:
        json.dump(best_params, f, indent=2)

    print(f"\nSaved best params to {args.output}")
    print(json.dumps(best_params, indent=2))


if __name__ == "__main__":
    main()
