import pandas as pd
import numpy as np

NUMERIC_COLS = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "charges_per_month_ratio", "services_count"
]

CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies"
]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    
    # Очищення TotalCharges (у сирих даних 11 пропусків для клієнтів з tenure=0)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["TotalCharges"] = data["TotalCharges"].fillna(data["MonthlyCharges"])
    data["SeniorCitizen"] = pd.to_numeric(data["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
    
    # Похідні ознаки (Feature Engineering)
    avg_historic = data["TotalCharges"] / np.maximum(data["tenure"], 1)
    data["charges_per_month_ratio"] = data["MonthlyCharges"] / np.maximum(avg_historic, 1)
    data["services_count"] = (data[SERVICE_COLS] == "Yes").sum(axis=1)
    
    return data

def generate_retention_recommendations(client_data: dict, churn_prob: float) -> dict:
    """Автоматичний модуль формування рекомендацій для утримання клієнта."""
    if churn_prob < 0.35:
        risk_level = "Низький"
        actions = ["Стандартна програма лояльності. Додаткові витрати на утримання не потрібні."]
        expected_save_pct = 0
    elif churn_prob < 0.65:
        risk_level = "Середній"
        actions = []
        expected_save_pct = 25
    else:
        risk_level = "Високий"
        actions = []
        expected_save_pct = 45

    if churn_prob >= 0.35:
        if client_data.get("Contract") == "Month-to-month":
            actions.append("Запропонувати перехід на річний контракт зі знижкою 15% на перші 3 місяці.")
        if client_data.get("InternetService") == "Fiber optic" and float(client_data.get("MonthlyCharges", 0)) > 75:
            actions.append("Надати безкоштовний пакет TechSupport або OnlineSecurity на 6 місяців для виправдання високого тарифу.")
        if int(client_data.get("tenure", 0)) <= 6:
            actions.append("Призначити персональний онбординг-дзвінок менеджера (критичний період перших 6 місяців).")
        if client_data.get("PaymentMethod") == "Electronic check":
            actions.append("Запропонувати бонус $5 за підключення автоплатежу з банківської картки.")
        if not actions:
            actions.append("Надати персональний промокод на знижку 10% на наступний розрахунковий період.")

    return {
        "risk_level": risk_level,
        "recommendations": actions,
        "estimated_churn_reduction_pct": expected_save_pct
    }