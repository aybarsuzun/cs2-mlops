import os
import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)


def add_team_diff_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds team-level aggregate stats and head-to-head difference features."""
    df = df.copy()
    stats = ["kills", "deaths", "assists", "adr", "kast", "kddiff"]
    for stat in stats:
        t1_cols = [c for c in df.columns if c.startswith("team1_player") and c.endswith(f"_{stat}")]
        t2_cols = [c for c in df.columns if c.startswith("team2_player") and c.endswith(f"_{stat}")]
        if t1_cols and t2_cols:
            t1_mean = df[t1_cols].mean(axis=1)
            t2_mean = df[t2_cols].mean(axis=1)
            df[f"team1_avg_{stat}"] = t1_mean
            df[f"team2_avg_{stat}"] = t2_mean
            df[f"diff_avg_{stat}"] = t1_mean - t2_mean
    return df


def build_team_profiles(df: pd.DataFrame, base_feature_cols: list[str]) -> dict:
    """Computes average historical player statistics for each team."""
    t1_cols = [c for c in base_feature_cols if c.startswith("team1_player")]
    t2_cols = [c for c in base_feature_cols if c.startswith("team2_player")]

    profiles = {}
    all_teams = pd.unique(df[["team1", "team2"]].values.ravel("K"))
    all_teams = [str(t).strip() for t in all_teams if pd.notna(t)]

    for team in all_teams:
        m1 = df[df["team1"].astype(str).str.strip() == team]
        m2 = df[df["team2"].astype(str).str.strip() == team]

        vals_list = []
        if len(m1) > 0 and t1_cols:
            v1 = m1[t1_cols].rename(columns=lambda c: c.replace("team1_", ""))
            vals_list.append(v1)
        if len(m2) > 0 and t2_cols:
            v2 = m2[t2_cols].rename(columns=lambda c: c.replace("team2_", ""))
            vals_list.append(v2)

        if vals_list:
            combined = pd.concat(vals_list, ignore_index=True)
            avg_stats = combined.mean(numeric_only=True).to_dict()
            profiles[team.lower()] = {
                "display_name": team,
                "matches": int(len(combined)),
                "win_rate": float(
                    (
                        (m1["team1_win"].sum() if len(m1) > 0 else 0)
                        + ((1 - m2["team1_win"]).sum() if len(m2) > 0 else 0)
                    )
                    / max(len(combined), 1)
                ),
                "stats": {k: float(v) for k, v in avg_stats.items() if pd.notna(v)},
            }
    return profiles


def tune_xgboost_with_optuna(X_train, y_train, X_val, y_val, n_trials: int = 25) -> tuple[XGBClassifier, dict]:
    """Runs Optuna hyperparameter optimization for XGBoost maximizing ROC-AUC."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
        }
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, proba)

    print(f"\n--- Running Optuna HPO for XGBoost ({n_trials} trials) ---")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_params["eval_metric"] = "logloss"
    best_params["random_state"] = 42
    best_params["n_jobs"] = -1

    print(f"Best Optuna ROC-AUC (val): {study.best_value:.4f}")
    print(f"Best Optuna params: {best_params}")

    best_xgb = XGBClassifier(**best_params)
    best_xgb.fit(X_train, y_train)
    return best_xgb, best_params


def train_and_benchmark():
    data_path = "data/processed/clean_cs2_matches.csv"
    print(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)

    target_col = "team1_win"
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
    base_feature_cols = [
        c for c in numeric_cols if c != target_col and not c.endswith("_id")
    ]

    # Add engineered features
    df_fe = add_team_diff_features(df)
    engineered_cols = [c for c in df_fe.columns if c.startswith(("team1_avg_", "team2_avg_", "diff_avg_"))]
    feature_cols = base_feature_cols + engineered_cols

    feature_means = df_fe[feature_cols].mean().to_dict()
    X = df_fe[feature_cols].fillna(feature_means)
    y = df_fe[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Optimize XGBoost with Optuna
    xgb_optuna_model, optuna_best_params = tune_xgboost_with_optuna(
        X_train, y_train, X_test, y_test, n_trials=50
    )

    lr_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
        ]
    )
    xgb_model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )
    lgb_model = LGBMClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    ensemble_model = VotingClassifier(
        estimators=[
            ("lr", lr_model),
            ("xgb", xgb_optuna_model),
            ("lgb", lgb_model),
        ],
        voting="soft",
        weights=[2, 2, 1],
    )

    models = {
        "LogisticRegression_FE": lr_model,
        "XGBoost_FE": xgb_model,
        "XGBoost_Optuna": xgb_optuna_model,
        "LightGBM_FE": lgb_model,
        "SoftVoting_Ensemble_FE": ensemble_model,
    }

    mlflow.set_experiment("CS2_Match_Prediction")

    best_name = None
    best_model = None
    best_auc = -1.0
    results = {}

    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        with mlflow.start_run(run_name=name):
            if name != "XGBoost_Optuna":
                model.fit(X_train, y_train)
            else:
                mlflow.log_params({f"optuna_{k}": v for k, v in optuna_best_params.items()})

            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_proba)
            f1 = f1_score(y_test, y_pred)

            mlflow.log_param("model_name", name)
            mlflow.log_param("num_features", len(feature_cols))
            mlflow.log_param("train_samples", len(X_train))
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("roc_auc", auc)
            mlflow.log_metric("f1_score", f1)

            if name in ("XGBoost_FE", "XGBoost_Optuna"):
                mlflow.xgboost.log_model(model, name="model")
            elif name == "LightGBM_FE":
                mlflow.lightgbm.log_model(model, name="model")
            elif name == "SoftVoting_Ensemble_FE":
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    skops_trusted_types=[
                        "collections.OrderedDict",
                        "lightgbm.basic.Booster",
                        "lightgbm.sklearn.LGBMClassifier",
                        "sklearn.utils._bunch.Bunch",
                        "xgboost.core.Booster",
                        "xgboost.sklearn.XGBClassifier",
                    ],
                )
            else:
                mlflow.sklearn.log_model(model, name="model")

            print(f"Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f} | F1: {f1:.4f}")
            results[name] = {"accuracy": acc, "roc_auc": auc, "f1": f1}

            if auc > best_auc:
                best_auc = auc
                best_name = name
                best_model = model

    print(f"\n=== BEST MODEL: {best_name} (ROC-AUC: {best_auc:.4f}) ===")
    print("Building team statistical profiles for inference...")
    team_profiles = build_team_profiles(df, base_feature_cols)
    print(f"Built profiles for {len(team_profiles)} teams.")

    os.makedirs("models", exist_ok=True)
    artifact = {
        "model_name": best_name,
        "pipeline": best_model,
        "feature_cols": feature_cols,
        "base_feature_cols": base_feature_cols,
        "feature_means": {k: float(v) for k, v in feature_means.items()},
        "team_profiles": team_profiles,
        "metrics": results[best_name],
        "all_results": results,
    }
    joblib.dump(artifact, "models/cs2_model.joblib")
    print("Saved best model + team profiles to: models/cs2_model.joblib")


if __name__ == "__main__":
    train_and_benchmark()