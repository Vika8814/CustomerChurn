import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
from sklearn.inspection import permutation_importance

from features import engineer_features, NUMERIC_COLS, CATEGORICAL_COLS

FEATURE_UA_NAMES = {
    "Contract": "Тип контракту",
    "tenure": "Стаж клієнта (міс.)",
    "MonthlyCharges": "Щомісячний платіж ($)",
    "TotalCharges": "Загальні витрати ($)",
    "InternetService": "Тип інтернету",
    "PaymentMethod": "Спосіб оплати",
    "OnlineSecurity": "Онлайн-безпека",
    "TechSupport": "Техпідтримка",
    "PaperlessBilling": "Електронний рахунок",
    "charges_per_month_ratio": "Динаміка чеку",
    "services_count": "Кількість сервісів",
    "SeniorCitizen": "Вікова група 65+",
    "OnlineBackup": "Хмарний бекап",
    "DeviceProtection": "Захист пристрою",
    "MultipleLines": "Кілька ліній",
    "Dependents": "Утриманці",
    "Partner": "Наявність сім'ї",
    "StreamingTV": "Стрімінг ТБ",
    "StreamingMovies": "Стрімінг фільмів",
    "PhoneService": "Телефонний зв'язок",
    "gender": "Стать"
}

def main():
    print("1. Завантаження та очищення даних...")
    df = pd.read_csv("data/churn_data.csv")
    df = df.dropna(subset=["Churn"])
    df["target"] = (df["Churn"] == "Yes").astype(int)
    
    df_clean = engineer_features(df)
    all_features = NUMERIC_COLS + CATEGORICAL_COLS
    X = df_clean[all_features]
    y = df_clean["target"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), NUMERIC_COLS),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), CATEGORICAL_COLS)
        ]
    )

    models = {
        "Бейзлайн (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced", n_jobs=1),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss", n_jobs=1),
        "LightGBM (HistGB)": HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=31, learning_rate=0.05, random_state=42)
    }

    models["Ансамбль XGBoost + LightGBM"] = VotingClassifier(
        estimators=[
            ("xgb", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss", n_jobs=1)),
            ("lgbm", HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=31, learning_rate=0.05, random_state=42))
        ],
        voting="soft",
        n_jobs=1
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    best_model_name = None
    best_cv_auc = -1
    best_pipeline = None

    print("2. Навчання та крос-валідація моделей...")
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        mean_cv_auc = float(np.mean(cv_scores))
        
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        
        metrics = {
            "model": name,
            "cv_roc_auc": round(mean_cv_auc, 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4)
        }
        results.append(metrics)
        print(f" -> {name}: CV ROC-AUC={metrics['cv_roc_auc']}, Test ROC-AUC={metrics['test_roc_auc']}, F1={metrics['f1']}")

        if mean_cv_auc > best_cv_auc and "Бейзлайн" not in name:
            best_cv_auc = mean_cv_auc
            best_model_name = name
            best_pipeline = pipe

    print(f"\n3. Обрана найкраща модель: {best_model_name} (CV ROC-AUC = {best_cv_auc:.4f})")
    joblib.dump(best_pipeline, "models/churn_model.joblib")

    # Важливість ознак перестановкою (Permutation Importance) на тестовій вибірці
    perm = permutation_importance(best_pipeline, X_test, y_test, n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=1)
    feat_imp = []
    for col, imp in zip(all_features, perm.importances_mean):
        feat_imp.append({
            "feature": FEATURE_UA_NAMES.get(col, col),
            "importance": round(max(0.0, float(imp)), 4)
        })
    feat_imp = sorted(feat_imp, key=lambda x: x["importance"], reverse=True)[:10]

    # Розподіл ймовірностей на тестовій вибірці (для гістограми з Лістингу 7)
    test_probs = best_pipeline.predict_proba(X_test)[:, 1]
    hist_counts, hist_edges = np.histogram(test_probs * 100, bins=10, range=(0, 100))
    prob_hist = [
        {"range": f"{int(hist_edges[i])}-{int(hist_edges[i+1])}%", "clients": int(hist_counts[i])}
        for i in range(len(hist_counts))
    ]

    eda_summary = {
        "total_clients": int(len(df_clean)),
        "churn_rate_pct": round(float(y.mean() * 100), 2),
        "avg_monthly_charges": round(float(df_clean["MonthlyCharges"].mean()), 2),
        "avg_tenure": round(float(df_clean["tenure"].mean()), 1),
        "high_risk_count": int((best_pipeline.predict_proba(X)[:, 1] > 0.7).sum()),
        "potential_annual_loss": round(float(df_clean.loc[best_pipeline.predict_proba(X)[:, 1] > 0.7, "MonthlyCharges"].sum() * 12), 0),
        "churn_by_contract": df_clean.groupby("Contract")["target"].mean().mul(100).round(2).to_dict(),
        "churn_by_internet": df_clean.groupby("InternetService")["target"].mean().mul(100).round(2).to_dict(),
        "churn_by_payment": df_clean.groupby("PaymentMethod")["target"].mean().mul(100).round(2).to_dict(),
        "feature_importance": feat_imp,
        "prob_distribution": prob_hist,
        "best_model_name": best_model_name,
        "models_comparison": results
    }
    with open("models/stats_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, ensure_ascii=False, indent=2)

    print("4. Усі артефакти та статистика успішно збережені!")

if __name__ == "__main__":
    main()