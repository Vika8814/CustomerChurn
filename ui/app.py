import os
import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API_URL = os.getenv("API_URL", "http://flask-api:5000")

st.set_page_config(
    page_title="ChurnPulse AI — Система прогнозування відтоку",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    /* Приховуємо стандартні елементи та бічну панель */
    #MainMenu, header, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }

    /* Теплий пастельний кремово-пісочний фон */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #F4F1EA !important;
        color: #374151 !important;
    }

    .block-container, [data-testid="stMainBlockContainer"] {
        padding-top: 1.2rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2.5rem !important;
        padding-right: 2.5rem !important;
        max-width: 1400px !important;
    }

    p, span, label, div, h1, h2, h3, h4, h5 {
        color: #374151;
    }

    /* Рівна висота колонок у рядку */
    [data-testid="stHorizontalBlock"] {
        align-items: stretch !important;
    }
    [data-testid="stColumn"] {
        display: flex !important;
        flex-direction: column !important;
    }
    [data-testid="stColumn"] > div {
        flex: 1 !important;
        display: flex !important;
        flex-direction: column !important;
    }

    /* Скидаємо зайві внутрішні обгортки */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: transparent !important;
        border: none !important;
        padding: 0 !important;
        box-shadow: none !important;
    }

    /* Молочно-білі картки однакового розміру з чіткою рамкою */
    [data-testid="stColumn"] > div > [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stMainBlockContainer"] > div > div > div > [data-testid="stVerticalBlockBorderWrapper"] {
        flex: 1 !important;
        background-color: #FCFBF8 !important;
        border: 1px solid #E2DDD2 !important;
        border-radius: 16px !important;
        padding: 24px 26px !important;
        box-shadow: 0 2px 10px rgba(92, 87, 78, 0.04) !important;
    }

    /* Верхня навігаційна панель */
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
        background-color: #FCFBF8;
        border: 1px solid #E2DDD2;
        border-radius: 16px;
        padding: 16px 24px;
        margin-bottom: 16px;
    }
    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .brand-icon {
        width: 40px;
        height: 40px;
        border-radius: 11px;
        background-color: #DCE7DF;
        border: 1px solid #B9CEBF;
        color: #355E42 !important;
        font-weight: 800;
        font-size: 1.05rem;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .brand-name {
        font-size: 1.32rem;
        font-weight: 800;
        color: #292524 !important;
        letter-spacing: -0.02em;
    }
    .brand-desc {
        font-size: 0.8rem;
        color: #78716C !important;
    }
    .status-pills {
        display: flex;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
    }
    .pill-item {
        background-color: #F4F1EA;
        border: 1px solid #E2DDD2;
        padding: 6px 12px;
        border-radius: 9px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #57534E !important;
    }
    .pill-live {
        background-color: #E3EDE6;
        border: 1px solid #C2D6C8;
        color: #355E42 !important;
        padding: 6px 12px;
        border-radius: 9px;
        font-size: 0.78rem;
        font-weight: 700;
    }

    /* Рядок KPI-карток */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 16px;
    }
    .kpi-box {
        background-color: #FCFBF8;
        border: 1px solid #E2DDD2;
        border-top: 4px solid #84A98C;
        border-radius: 14px;
        padding: 14px 20px;
    }
    .kpi-box.warn { border-top-color: #D9A066; }
    .kpi-box.danger { border-top-color: #D48484; }
    .kpi-box.info { border-top-color: #8FA8BE; }

    .kpi-title {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #78716C !important;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .kpi-num {
        font-size: 1.6rem;
        font-weight: 800;
        color: #292524 !important;
    }
    .kpi-note {
        font-size: 0.75rem;
        color: #8C857B !important;
        margin-top: 2px;
    }

    /* Вкладки */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #EAE5DA;
        border: 1px solid #DDD7CA;
        border-radius: 12px;
        padding: 5px;
        gap: 6px;
        margin-bottom: 18px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border-radius: 9px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        color: #57534E !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FCFBF8 !important;
        color: #2C4A36 !important;
        font-weight: 700 !important;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.05);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Поля вводу та селекти */
    input, select, [data-baseweb="select"] > div, [data-baseweb="input"] > div {
        background-color: #F4F1EA !important;
        color: #292524 !important;
        border-color: #DCD6C8 !important;
        border-radius: 9px !important;
    }

    /* Кнопки */
    button[kind="primary"] {
        background-color: #789B82 !important;
        color: #FFFFFF !important;
        border: none !important;
        font-weight: 700 !important;
        border-radius: 10px !important;
        padding: 0.6rem 1rem !important;
    }
    button[kind="primary"]:hover {
        background-color: #668870 !important;
    }
    button[kind="secondary"] {
        background-color: #EFECE4 !important;
        color: #374151 !important;
        border: 1px solid #D6D0C4 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }

    .card-heading {
        font-size: 1.15rem;
        font-weight: 800;
        color: #292524 !important;
        margin: 0 0 14px 0;
        padding-bottom: 10px;
        border-bottom: 1px solid #EDE9DF;
    }

    .sec-label {
        font-size: 0.71rem;
        font-weight: 700;
        color: #5C7C66 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin: 14px 0 6px 0;
    }

    .action-row {
        display: flex;
        align-items: flex-start;
        gap: 10px;
        background-color: #F6F4EF;
        border: 1px solid #E5E0D5;
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 8px;
        font-size: 0.86rem;
        line-height: 1.4;
        color: #374151 !important;
    }
    .action-num {
        width: 20px;
        height: 20px;
        border-radius: 6px;
        background-color: #DCE7DF;
        color: #2C4A36 !important;
        font-size: 0.74rem;
        font-weight: 800;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 1px;
    }

    /* Метрики Streamlit */
    div[data-testid="stMetric"] {
        background-color: #F4F1EA !important;
        border: 1px solid #E2DDD2 !important;
        border-radius: 12px !important;
        padding: 12px 16px !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #78716C !important;
        font-size: 0.72rem !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #292524 !important;
        font-size: 1.25rem !important;
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)

# Отримання агрегованої статистики
try:
    stats = requests.get(f"{API_URL}/stats/summary", timeout=3).json()
    api_online = True
except Exception:
    stats, api_online = {}, False

best_m = next((m for m in stats.get("models_comparison", []) if m.get("model") == stats.get("best_model_name")), {})
b_name = stats.get("best_model_name", "XGBoost")
roc_s = f"{best_m.get('test_roc_auc', 0.843):.3f}"
f1_s = f"{best_m.get('f1', 0.581):.3f}"

# --- ВЕРХНЯ КОМАНДНА ПАНЕЛЬ ---
status_html = '<span class="pill-live">● API + Redis + MongoDB: Онлайн</span>' if api_online else '<span class="pill-item">Сервіс офлайн</span>'
st.markdown(f"""
<div class="topbar">
    <div class="brand-wrap">
        <div class="brand-icon">CP</div>
        <div>
            <div class="brand-name">ChurnPulse AI</div>
            <div class="brand-desc">Інтелектуальна платформа утримання клієнтів • Telco Churn Analytics</div>
        </div>
    </div>
    <div class="status-pills">
        {status_html}
        <span class="pill-item">Модель: <b>{b_name}</b></span>
        <span class="pill-item">Test ROC-AUC: <b>{roc_s}</b></span>
        <span class="pill-item">F1-Score: <b>{f1_s}</b></span>
    </div>
</div>
""", unsafe_allow_html=True)

# --- ВЕРХНІЙ РЯДОК KPI ---
total_cl = f"{stats.get('total_clients', 7043):,}".replace(",", " ")
churn_rt = f"{stats.get('churn_rate_pct', 26.54)}%"
high_rk = f"{stats.get('high_risk_count', 609):,}".replace(",", " ")
pot_loss = f"${stats.get('potential_annual_loss', 604345):,.0f}".replace(",", " ")

st.markdown(f"""
<div class="kpi-grid">
    <div class="kpi-box">
        <div class="kpi-title">Абонентська база</div>
        <div class="kpi-num">{total_cl}</div>
        <div class="kpi-note">активних профілів у датасеті</div>
    </div>
    <div class="kpi-box warn">
        <div class="kpi-title">Історичний відтік</div>
        <div class="kpi-num">{churn_rt}</div>
        <div class="kpi-note">частка розірваних контрактів</div>
    </div>
    <div class="kpi-box danger">
        <div class="kpi-title">Критичний сегмент</div>
        <div class="kpi-num">{high_rk}</div>
        <div class="kpi-note">клієнтів із ризиком &gt; 70%</div>
    </div>
    <div class="kpi-box info">
        <div class="kpi-title">Річний дохід під ризиком</div>
        <div class="kpi-num">{pot_loss}</div>
        <div class="kpi-note">потенційні втрати виручки</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- НАВІГАЦІЯ РОЗДІЛАМИ ---
tab1, tab2, tab3, tab4 = st.tabs([
    "Скоринг клієнта та CSV-аналіз",
    "Аналітика сегментів та факторів",
    "Валідація моделей ML",
    "Системний моніторинг та кеш"
])

# ==================== РОЗДІЛ 1: СКОРИНГ ====================
with tab1:
    # Симетричні 2 колонки 1:1 однакової ширини та висоти
    col_form, col_res = st.columns([1, 1], gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Параметри абонента</div>', unsafe_allow_html=True)

            # Усі 3 поля однакового типу (number_input) — ідеально рівна лінія
            c1, c2, c3 = st.columns(3, gap="medium")
            tenure = c1.number_input("Стаж (міс.)", min_value=0, max_value=100, value=4, step=1, key="s_tenure")
            monthly_charges = c2.number_input("Місячний тариф ($)", min_value=15.0, max_value=150.0, value=89.5, step=0.5, key="s_monthly")
            total_charges = c3.number_input("Накопичено ($)", min_value=0.0, max_value=10000.0, value=358.0, step=10.0, key="s_total")

            st.markdown('<div class="sec-label">Умови обслуговування</div>', unsafe_allow_html=True)
            c4, c5 = st.columns(2, gap="medium")
            contract = c4.selectbox("Контракт", ["Month-to-month", "One year", "Two year"], key="s_contract")
            payment_method = c5.selectbox("Метод оплати", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ], key="s_pay")

            st.markdown('<div class="sec-label">Цифрові сервіси та профіль</div>', unsafe_allow_html=True)
            c6, c7, c8 = st.columns(3, gap="medium")
            internet_service = c6.selectbox("Інтернет", ["Fiber optic", "DSL", "No"], key="s_net")
            tech_support = c7.selectbox("Техпідтримка", ["No", "Yes", "No internet service"], key="s_tech")
            online_security = c8.selectbox("Кіберзахист", ["No", "Yes", "No internet service"], key="s_sec")

            c9, c10, c11 = st.columns(3, gap="medium")
            paperless = c9.selectbox("E-рахунок", ["Yes", "No"], key="s_pap")
            senior = c10.selectbox("Вік 65+", ["Ні", "Так"], key="s_sen")
            partner = c11.selectbox("Сім'я", ["No", "Yes"], key="s_part")

            st.write("")
            run_btn = st.button("Виконати оцінку ризику", type="primary", use_container_width=True, key="s_btn")

    with col_res:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Результат скорингу та стратегія утримання</div>', unsafe_allow_html=True)
            if run_btn and api_online:
                payload = {
                    "gender": "Male",
                    "SeniorCitizen": 1 if senior == "Так" else 0,
                    "Partner": partner,
                    "Dependents": "No",
                    "PhoneService": "Yes",
                    "MultipleLines": "No",
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": "No",
                    "DeviceProtection": "No",
                    "TechSupport": tech_support,
                    "StreamingTV": "Yes",
                    "StreamingMovies": "Yes",
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment_method,
                    "tenure": tenure,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges
                }
                res = requests.post(f"{API_URL}/predict/churn", json=payload).json()
                prob = float(res["churn_probability_pct"])
                risk = res["risk_level"]

                gauge_color = "#C97A7E" if risk == "Високий" else ("#D4A36A" if risk == "Середній" else "#789B82")

                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob,
                    number={"suffix": "%", "font": {"size": 38, "color": "#292524"}},
                    title={"text": f"Рівень ризику: {risk.upper()}", "font": {"size": 13, "color": gauge_color}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#78716C"},
                        "bar": {"color": gauge_color},
                        "bgcolor": "#EFECE4",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 40], "color": "#E3EDE6"},
                            {"range": [40, 70], "color": "#F5EAD8"},
                            {"range": [70, 100], "color": "#F3E1E2"}
                        ]
                    }
                ))
                fig_gauge.update_layout(
                    height=195, margin=dict(t=32, b=5, l=20, r=20),
                    paper_bgcolor="#FCFBF8", font={"color": "#374151"}
                )
                st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

                st.markdown('<div class="sec-label" style="margin-top:4px;">Рекомендовані дії для менеджера</div>', unsafe_allow_html=True)
                for idx, rec in enumerate(res["recommendations"], 1):
                    st.markdown(
                        f'<div class="action-row"><div class="action-num">{idx}</div><div>{rec}</div></div>',
                        unsafe_allow_html=True
                    )

                cache_lbl = "HIT (Redis)" if res["cached"] else "MISS (Розрахунок ML)"
                st.caption(
                    f"Річний чек: **${round(monthly_charges * 12, 2)}** • "
                    f"Зниження ризику: **-{res['estimated_churn_reduction_pct']}%** • "
                    f"Час відповіді: **{res['latency_ms']} мс** ({cache_lbl})"
                )
            else:
                st.info("Налаштуйте параметри абонента ліворуч та натисніть **«Виконати оцінку ризику»**, щоб побудувати індикатор ймовірності та план утримання.")

    st.write("")
    with st.container(border=True):
        st.markdown('<div class="card-heading">Масова перевірка клієнтської бази (CSV)</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Оберіть файл формату CSV для пакетної класифікації", type=["csv"], key="pastel_csv")
        if uploaded_file is not None and api_online:
            df_up = pd.read_csv(uploaded_file).head(200)
            probs = []
            high_risk_rows = []
            for _, row in df_up.iterrows():
                row_dict = row.to_dict()
                r = requests.post(f"{API_URL}/predict/churn", json=row_dict).json()
                p = float(r.get("churn_probability_pct", 0))
                probs.append(p)
                if p > 70.0:
                    high_risk_rows.append({
                        "ID абонента": row_dict.get("customerID", "—"),
                        "Контракт": row_dict.get("Contract", "—"),
                        "Стаж (міс.)": row_dict.get("tenure", 0),
                        "Тариф ($)": row_dict.get("MonthlyCharges", 0),
                        "Ризик відтоку (%)": p,
                        "Пріоритетна дія": r.get("recommendations", ["—"])[0]
                    })

            df_up["churn_prob"] = probs
            m1, m2, m3, m4 = st.columns(4, gap="medium")
            m1.metric("Оброблено записів", len(df_up))
            m2.metric("Критичний ризик (>70%)", len(high_risk_rows))
            m3.metric("Середня ймовірність", f"{df_up['churn_prob'].mean():.1f}%")
            pot_loss_batch = df_up.loc[df_up["churn_prob"] > 70, "MonthlyCharges"].sum() * 12 if "MonthlyCharges" in df_up else 0
            m4.metric("Виручка під загрозою", f"${pot_loss_batch:,.0f}")

            if high_risk_rows:
                st.dataframe(pd.DataFrame(high_risk_rows), use_container_width=True, hide_index=True)

# ==================== РОЗДІЛ 2: АНАЛІТИКА СЕГМЕНТІВ ====================
with tab2:
    if stats:
        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Рівень відтоку за типом контракту та технологією мережі</div>', unsafe_allow_html=True)
                c_labels = [f"Контракт: {k}" for k in stats["churn_by_contract"].keys()] + [f"Мережа: {k}" for k in stats["churn_by_internet"].keys()]
                c_values = [float(v) for v in stats["churn_by_contract"].values()] + [float(v) for v in stats["churn_by_internet"].values()]
                fig_horiz = go.Figure(go.Bar(
                    y=c_labels[::-1],
                    x=c_values[::-1],
                    orientation="h",
                    text=[f"{v:.1f}%" for v in c_values[::-1]],
                    textposition="outside",
                    marker_color="#789B82"
                ))
                fig_horiz.update_layout(
                    height=340, margin=dict(t=10, b=10, l=10, r=45),
                    plot_bgcolor="#FCFBF8", paper_bgcolor="#FCFBF8", font={"color": "#374151"},
                    xaxis=dict(range=[0, 52], title="Частка відтоку, %", showgrid=True, gridcolor="#EDEAE2")
                )
                st.plotly_chart(fig_horiz, use_container_width=True, config={"displayModeBar": False})

        with col_b:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Гістограма розподілу скорингового балу (Тестова вибірка)</div>', unsafe_allow_html=True)
                prob_dist = stats.get("prob_distribution", [])
                if prob_dist:
                    df_p = pd.DataFrame(prob_dist)
                    fig_hist = go.Figure(go.Bar(
                        x=df_p["range"].tolist(),
                        y=df_p["clients"].tolist(),
                        marker_color="#8FA8BE"
                    ))
                    fig_hist.update_layout(
                        height=340, margin=dict(t=10, b=10, l=10, r=10),
                        plot_bgcolor="#FCFBF8", paper_bgcolor="#FCFBF8", font={"color": "#374151"},
                        xaxis=dict(title="Інтервал ймовірності відтоку"),
                        yaxis=dict(title="Кількість абонентів", showgrid=True, gridcolor="#EDEAE2")
                    )
                    st.plotly_chart(fig_hist, use_container_width=True, config={"displayModeBar": False})

# ==================== РОЗДІЛ 3: ВАЛІДАЦІЯ МОДЕЛЕЙ ====================
with tab3:
    if stats and "models_comparison" in stats:
        col_m1, col_m2 = st.columns([1.15, 1], gap="large")
        with col_m1:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Порівняльний бенчмарк алгоритмів (5-Fold CV та Test)</div>', unsafe_allow_html=True)
                df_raw = pd.DataFrame(stats["models_comparison"])
                col_map = {
                    "model": "Алгоритм",
                    "cv_roc_auc": "CV ROC-AUC",
                    "test_roc_auc": "Test ROC-AUC",
                    "f1": "F1-Score",
                    "precision": "Precision",
                    "recall": "Recall",
                    "accuracy": "Accuracy"
                }
                ordered = [c for c in col_map.keys() if c in df_raw.columns]
                df_m = df_raw[ordered].rename(columns=col_map)
                st.dataframe(df_m, use_container_width=True, hide_index=True)

                algos = df_m["Алгоритм"].astype(str).tolist()
                fig_m = go.Figure()
                for m_col, clr in [("Test ROC-AUC", "#789B82"), ("Accuracy", "#8FA8BE"), ("F1-Score", "#D9A066")]:
                    if m_col in df_m.columns:
                        vals = pd.to_numeric(df_m[m_col], errors="coerce").fillna(0).tolist()
                        fig_m.add_trace(go.Bar(name=m_col, x=algos, y=vals, marker_color=clr))
                fig_m.update_layout(
                    barmode="group", height=290, margin=dict(t=15, b=10, l=10, r=10),
                    plot_bgcolor="#FCFBF8", paper_bgcolor="#FCFBF8", font={"color": "#374151"},
                    yaxis=dict(range=[0, 1.0], showgrid=True, gridcolor="#EDEAE2")
                )
                st.plotly_chart(fig_m, use_container_width=True, config={"displayModeBar": False})

        with col_m2:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Рейтинг впливу ознак (Permutation Importance)</div>', unsafe_allow_html=True)
                fi_list = stats.get("feature_importance", [])
                if fi_list:
                    df_fi = pd.DataFrame(fi_list).iloc[::-1]
                    fig_fi = go.Figure(go.Bar(
                        y=df_fi["feature"].tolist(),
                        x=df_fi["importance"].astype(float).tolist(),
                        orientation="h",
                        marker_color="#789B82"
                    ))
                    fig_fi.update_layout(
                        height=440, margin=dict(t=10, b=10, l=10, r=20),
                        plot_bgcolor="#FCFBF8", paper_bgcolor="#FCFBF8", font={"color": "#374151"},
                        xaxis=dict(title="Падіння ROC-AUC при пермутації", showgrid=True, gridcolor="#EDEAE2")
                    )
                    st.plotly_chart(fig_fi, use_container_width=True, config={"displayModeBar": False})

# ==================== РОЗДІЛ 4: МОНІТОРИНГ ====================
with tab4:
    with st.container(border=True):
        h1, h2 = st.columns([4, 1])
        h1.markdown('<div class="card-heading" style="border:none; margin:0; padding:0;">Телеметрія мікросервісів та історія запитів (MongoDB)</div>', unsafe_allow_html=True)
        if h2.button("Оновити дані", use_container_width=True, key="btn_ref_pastel"):
            st.rerun()

        st.write("")
        s1, s2, s3 = st.columns(3, gap="medium")
        s1.metric("REST API (FLASK)", "АКТИВНИЙ" if api_online else "НЕДОСТУПНИЙ")
        s2.metric("REDIS IN-MEMORY CACHE", "УВІМКНЕНО (TTL 3600 с)" if api_online else "—")
        s3.metric("MONGODB AUDIT LOG", "ПІДКЛЮЧЕНО" if api_online else "—")

        st.write("")
        if api_online:
            records = requests.get(f"{API_URL}/monitoring/recent").json().get("records", [])
            if records:
                df_l = pd.DataFrame(records)
                log_map = {
                    "timestamp": "Час запиту (UTC)",
                    "contract": "Контракт",
                    "tenure": "Стаж (міс.)",
                    "monthly_charges": "Тариф ($)",
                    "churn_probability_pct": "Ймовірність (%)",
                    "risk_level": "Статус ризику"
                }
                df_l = df_l.rename(columns={k: v for k, v in log_map.items() if k in df_l.columns})
                st.dataframe(df_l, use_container_width=True, hide_index=True)
            else:
                st.info("Журнал порожній. Виконайте перший розрахунок у першому розділі.")