import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, confusion_matrix
from features import engineer_features, NUMERIC_COLS, CATEGORICAL_COLS

# Стиль, ідентичний академічним графікам зі звіту (чиста сітка, без верхньої/правої рамки)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8

BLUE_MAIN = "#1D63DC"
BLUE_LIGHT = "#A8C7FA"
GRAY_LINE = "#4B5563"

os.makedirs("report_plots", exist_ok=True)

df = pd.read_csv("data/churn_data.csv").dropna(subset=["Churn"])
df["target"] = (df["Churn"] == "Yes").astype(int)
df_clean = engineer_features(df)

def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="-", alpha=0.35, color="#CCCCCC")
    ax.set_axisbelow(True)

# 1. Розподіл місячних платежів та стажу клієнтів (аналог Рис. 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
ax1.hist(df_clean["MonthlyCharges"], bins=35, color=BLUE_MAIN, edgecolor="white", linewidth=0.5)
ax1.axvline(df_clean["MonthlyCharges"].median(), color=GRAY_LINE, linewidth=1.5, label=f"Медіана: ${df_clean['MonthlyCharges'].median():.1f}")
ax1.set_title("Місячний платіж клієнта", fontweight="bold", loc="left")
ax1.set_xlabel("долари США ($)")
ax1.set_ylabel("Кількість клієнтів")
ax1.legend(frameon=False)
style_ax(ax1)

ax2.hist(df_clean["tenure"], bins=35, color=BLUE_MAIN, edgecolor="white", linewidth=0.5)
ax2.axvline(df_clean["tenure"].median(), color=GRAY_LINE, linewidth=1.5, label=f"Медіана: {df_clean['tenure'].median():.0f} міс.")
ax2.set_title("Стаж користування послугами (Tenure)", fontweight="bold", loc="left")
ax2.set_xlabel("місяці")
ax2.set_ylabel("Кількість клієнтів")
ax2.legend(frameon=False)
style_ax(ax2)

plt.tight_layout()
plt.savefig("report_plots/fig1_distributions.png", dpi=300)
plt.close()

# 2. Boxplot місячного платежу за типом контракту та статусом відтоку (аналог Рис. 2 та Рис. 5)
fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=300)
df_clean["Статус"] = df_clean["Churn"].map({"No": "Залишився", "Yes": "Пішов (Churn)"})
sns.boxplot(
    data=df_clean, x="Contract", y="MonthlyCharges", hue="Статус",
    palette={"Залишився": BLUE_LIGHT, "Пішов (Churn)": BLUE_MAIN},
    ax=ax, width=0.55, fliersize=2
)
ax.set_title("Розподіл щомісячного чеку за типом контракту та відтоком", fontweight="bold", loc="left")
ax.set_xlabel("Тип контракту")
ax.set_ylabel("Щомісячний платіж, $")
ax.legend(title="", frameon=False)
style_ax(ax)
plt.tight_layout()
plt.savefig("report_plots/fig2_contract_boxplot.png", dpi=300)
plt.close()

# 3. Кореляційна матриця Спірмена числових ознак (аналог Рис. 6)
num_cols_ua = {
    "target": "Відтік (Churn)",
    "tenure": "Стаж (міс.)",
    "MonthlyCharges": "Міс. платіж",
    "TotalCharges": "Загальні витрати",
    "charges_per_month_ratio": "Динаміка чеку",
    "services_count": "К-сть сервісів",
    "SeniorCitizen": "Вік 65+"
}
corr = df_clean[list(num_cols_ua.keys())].rename(columns=num_cols_ua).corr(method="spearman")
fig, ax = plt.subplots(figsize=(7.5, 6), dpi=300)
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
    cbar_kws={"shrink": 0.8}, ax=ax, annot_kws={"size": 9}
)
ax.set_title("Кореляційна матриця Спірмена", fontweight="bold", loc="left", pad=12)
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("report_plots/fig3_spearman_corr.png", dpi=300)
plt.close()

# 4. Порівняння моделей (аналог Рис. 7) та Важливість ознак (аналог Рис. 10)
with open("models/stats_summary.json", "r", encoding="utf-8") as f:
    stats = json.load(f)

df_m = pd.DataFrame(stats["models_comparison"]).sort_values("test_roc_auc", ascending=True)
fig, ax = plt.subplots(figsize=(8.5, 4), dpi=300)
colors = [BLUE_MAIN if m == stats["best_model_name"] else BLUE_LIGHT for m in df_m["model"]]
bars = ax.barh(df_m["model"], df_m["test_roc_auc"], color=colors, height=0.6)
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.008, bar.get_y() + bar.get_height()/2, f"{w:.4f}", va="center", fontsize=9)
ax.set_xlim(0.4, 0.92)
ax.set_xlabel("ROC-AUC на тестовій вибірці (більше значення = вища точність)")
ax.set_title("Порівняння якості моделей класифікації", fontweight="bold", loc="left")
style_ax(ax)
plt.tight_layout()
plt.savefig("report_plots/fig4_models_comparison.png", dpi=300)
plt.close()

df_fi = pd.DataFrame(stats["feature_importance"]).iloc[::-1]
fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
ax.barh(df_fi["feature"], df_fi["importance"], color=BLUE_MAIN, height=0.62)
ax.set_xlabel("Зниження ROC-AUC після перемішування ознаки")
ax.set_title("Важливість ознак (Permutation Importance)", fontweight="bold", loc="left")
style_ax(ax)
plt.tight_layout()
plt.savefig("report_plots/fig5_feature_importance.png", dpi=300)
plt.close()

# 5. ROC-крива та Матриця помилок (Confusion Matrix) найкращої моделі
model = joblib.load("models/churn_model.joblib")
X = df_clean[NUMERIC_COLS + CATEGORICAL_COLS]
y = df_clean["target"].to_numpy()
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
fpr, tpr, _ = roc_curve(y_test, y_prob)
ax1.plot(fpr, tpr, color=BLUE_MAIN, lw=2, label=f"{stats['best_model_name']} (AUC = {auc(fpr, tpr):.3f})")
ax1.plot([0, 1], [0, 1], color="#9CA3AF", linestyle="--", lw=1, label="Випадковий класифікатор")
ax1.set_xlabel("False Positive Rate (хибні спрацювання)")
ax1.set_ylabel("True Positive Rate (повнота / Recall)")
ax1.set_title("ROC-крива на тестовій вибірці", fontweight="bold", loc="left")
ax1.legend(frameon=False, loc="lower right")
style_ax(ax1)

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax2,
    xticklabels=["Залишився (0)", "Пішов (1)"],
    yticklabels=["Залишився (0)", "Пішов (1)"],
    annot_kws={"size": 12, "weight": "bold"}
)
ax2.set_xlabel("Прогноз моделі")
ax2.set_ylabel("Фактичний статус")
ax2.set_title("Матриця невідповідностей (Confusion Matrix)", fontweight="bold", loc="left")

plt.tight_layout()
plt.savefig("report_plots/fig6_roc_and_cm.png", dpi=300)
plt.close()

print("Готово! Усі 6 графіків збережено у папку report_plots/")