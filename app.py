"""
Streamlit Web Application: WALTQ – Water Quality Prediction and Analysis
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="WALTQ – Water Quality Prediction and Analysis",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Paths (existing dataset, saved model, and generated results)
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "water_potability.csv"
BEST_MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
COMPARISON_PATH = BASE_DIR / "results" / "model_comparison.csv"
CHARTS_DIR = BASE_DIR / "results" / "charts"
CM_DIR = BASE_DIR / "results" / "confusion_matrices"

# Compact white and light-blue dashboard styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #1E293B;
    }
    header[data-testid="stHeader"] {
        background-color: #FFFFFF;
        height: 1.8rem;
    }
    .block-container {
        padding-top: 2.4rem;
        padding-bottom: 1.2rem;
        max-width: 1180px;
    }
    label, .stMarkdown p, .stCaption, h1, h2, h3, h4 {
        color: #1E293B;
    }
    div[data-baseweb="select"] > div,
    div[data-testid="stNumberInput"] input {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
        border-color: #CBD5E1 !important;
    }
    button[kind="primaryFormSubmit"], button[kind="primary"] {
        background-color: #1E6BB8 !important;
        border-color: #1E6BB8 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    /* Compact top horizontal navigation bar */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-direction: row;
        flex-wrap: wrap;
        gap: 0.45rem;
        background-color: #F0F7FF;
        border: 1px solid #D6E8FA;
        border-radius: 10px;
        padding: 0.35rem 0.5rem;
        margin-bottom: 1rem;
    }
    div[data-testid="stRadio"] label {
        background-color: transparent;
        border-radius: 7px;
        padding: 0.35rem 0.9rem;
        margin: 0 !important;
        cursor: pointer;
        font-weight: 500;
    }
    div[data-testid="stRadio"] label[data-checked="true"],
    div[data-testid="stRadio"] label:has(input:checked) {
        background-color: #1E6BB8 !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stRadio"] label:has(input:checked) p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    div[data-testid="stRadio"] label > div:first-child {
        display: none;
    }
    .topbar {
        background-color: #F4F9FF;
        border: 1px solid #CBE4FB;
        border-left: 5px solid #1E6BB8;
        border-radius: 8px;
        padding: 0.75rem 1.2rem;
        margin-bottom: 0.6rem;
    }
    .topbar-title {
        color: #0F4C81;
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
    }
    .topbar-sub {
        color: #475569;
        font-size: 0.93rem;
        margin: 0.2rem 0 0 0;
    }
    .card {
        background-color: #F8FBFF;
        border: 1px solid #D6E8FA;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.55rem;
        height: 100%;
    }
    .card h4 {
        color: #0F4C81;
        font-size: 1.02rem;
        margin: 0 0 0.4rem 0;
    }
    .card p, .card li {
        font-size: 0.92rem;
        line-height: 1.45;
        margin-bottom: 0.3rem;
    }
    .kpi-card {
        background-color: #F0F7FF;
        border: 1px solid #CBE4FB;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        text-align: center;
    }
    .kpi-val {
        color: #1E6BB8;
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0;
    }
    .kpi-lbl {
        color: #475569;
        font-size: 0.85rem;
        margin-top: 0.15rem;
    }
    .wf-step {
        background-color: #F8FBFF;
        border: 1px solid #CBE4FB;
        border-top: 3px solid #1E6BB8;
        border-radius: 8px;
        padding: 0.75rem 0.85rem;
        text-align: center;
        height: 100%;
    }
    .wf-step strong {
        color: #0F4C81;
        display: block;
        font-size: 0.94rem;
        margin-bottom: 0.25rem;
    }
    .wf-step span {
        color: #475569;
        font-size: 0.84rem;
    }
    .wf-arrow {
        text-align: center;
        color: #1E6BB8;
        font-size: 1.35rem;
        font-weight: 700;
        padding-top: 1.1rem;
    }
    .result-potable {
        background-color: #EFFAF5;
        border: 1px solid #A7E3C6;
        border-left: 6px solid #1E8E5A;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-top: 0.75rem;
    }
    .result-non-potable {
        background-color: #FFF5F5;
        border: 1px solid #F5C2C7;
        border-left: 6px solid #C93B3B;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-top: 0.75rem;
    }
    .disclaimer-box {
        background-color: #F4F9FF;
        border: 1px solid #BFDDF9;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        font-size: 0.88rem;
        color: #1E3A5F;
        margin-top: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load the water potability dataset."""
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_comparison() -> pd.DataFrame:
    """Load saved model comparison metrics."""
    if COMPARISON_PATH.exists():
        return pd.read_csv(COMPARISON_PATH)
    return pd.DataFrame()


@st.cache_resource
def load_models() -> dict:
    """Load the saved Random Forest model and fit comparison baselines on the same split."""
    models = {}
    if BEST_MODEL_PATH.exists():
        models["Random Forest (Best Model)"] = joblib.load(BEST_MODEL_PATH)

    df = load_dataset()
    X = df.drop("Potability", axis=1)
    y = df["Potability"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    dt_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
        ]
    )
    dt_pipe.fit(X_train, y_train)
    models["Decision Tree"] = dt_pipe

    lr_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    models["Logistic Regression"] = lr_pipe

    return models


def render_home() -> None:
    """Section 1: Home dashboard."""
    df = load_dataset()
    total_records = len(df)
    num_features = df.shape[1] - 1
    missing_cells = int(df.isnull().sum().sum())

    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown(
            """
            <div class="card">
                <h4>WALTQ – Water Quality Prediction and Analysis</h4>
                <p>
                    <strong>WALTQ</strong> analyzes nine chemical and physical water quality measurements to
                    provide preliminary potability screening (<strong>Potable</strong> vs.
                    <strong>Non-Potable</strong>) using supervised machine learning models.
                </p>
                <p style="margin-bottom:0;">
                    Built as a complete machine learning pipeline: missing-value handling inside Scikit-learn,
                    multi-model evaluation, model persistence, and interactive sample prediction.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="card">
                <h4>Project Objectives</h4>
                <ul style="padding-left:1.15rem; margin-bottom:0;">
                    <li>Inspect 3,276 water samples for missing values, duplicates, and class balance.</li>
                    <li>Handle missing readings using leak-free median imputation pipelines.</li>
                    <li>Train and compare Logistic Regression, Decision Tree, and Random Forest.</li>
                    <li>Deliver an accessible web tool for preliminary water quality screening.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Key Dataset Statistics")
    k1, k2, k3 = st.columns(3)
    stats = [
        (f"{total_records:,}", "Total Water Samples"),
        (f"{num_features} Inputs + 1 Target", "Water Quality Features"),
        (f"{missing_cells:,} Cells (3 Columns)", "Missing Values Imputed"),
    ]
    for col, (val, lbl) in zip([k1, k2, k3], stats):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-val">{val}</div>
                    <div class="kpi-lbl">{lbl}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Machine Learning Workflow")
    w1, a1, w2, a2, w3, a3, w4 = st.columns([2.2, 0.35, 2.2, 0.35, 2.2, 0.35, 2.2])
    flow = [
        (w1, "1. Input Data", "9 water measurements (pH, Hardness, Solids, Sulfate, etc.)"),
        (w2, "2. Preprocessing", "Median imputation & scaling inside Scikit-learn pipeline"),
        (w3, "3. ML Prediction", "Random Forest classifies sample as Potable (1) or Non-Potable (0)"),
        (w4, "4. Screening Result", "Displays label, confidence, and median reference check"),
    ]
    for col, title, desc in flow:
        with col:
            st.markdown(f'<div class="wf-step"><strong>{title}</strong><span>{desc}</span></div>', unsafe_allow_html=True)
    for acol in [a1, a2, a3]:
        with acol:
            st.markdown('<div class="wf-arrow">&rarr;</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Screening Notice:</strong> Machine learning predictions in WALTQ support preliminary water quality
            analysis and do <strong>not</strong> replace certified laboratory water testing.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dataset_analysis() -> None:
    """Section 2: Dataset Analysis."""
    df = load_dataset()
    total_records = len(df)
    total_features = df.shape[1] - 1
    missing_total = int(df.isnull().sum().sum())
    pot_counts = df["Potability"].value_counts().sort_index()
    pot_pct = pot_counts.get(1, 0) / total_records * 100

    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        (f"{total_records:,}", "Total Records"),
        (f"{total_features}", "Input Features"),
        (f"{missing_total:,}", "Missing Values"),
        (f"{pot_pct:.1f}% / {100 - pot_pct:.1f}%", "Potable / Non-Potable"),
    ]
    for col, (val, lbl) in zip([c1, c2, c3, c4], kpis):
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-val">{val}</div><div class="kpi-lbl">{lbl}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### Potability Distribution")
        dist_img = CHARTS_DIR / "potability_distribution.png"
        if dist_img.exists():
            st.image(str(dist_img), width="stretch")
    with col_r:
        st.markdown("#### Missing Values by Feature")
        miss_img = CHARTS_DIR / "missing_values.png"
        if miss_img.exists():
            st.image(str(miss_img), width="stretch")

    t_l, t_r = st.columns([1, 1.45])
    with t_l:
        st.markdown("#### Missing-Value Summary")
        miss_df = pd.DataFrame(
            {
                "Feature": df.columns,
                "Missing": df.isnull().sum().values,
                "Percent (%)": (df.isnull().sum().values / total_records * 100).round(2),
            }
        )
        st.dataframe(miss_df, width="stretch", hide_index=True)

    with t_r:
        st.markdown("#### Feature Correlation Heatmap")
        corr_img = CHARTS_DIR / "correlation_heatmap.png"
        if corr_img.exists():
            st.image(str(corr_img), width="stretch")


def render_model_performance() -> None:
    """Section 3: Model Performance."""
    comp_df = load_comparison()
    if comp_df.empty:
        st.warning("Model comparison results not found. Run `python train_model.py` first.")
        return

    best = comp_df.iloc[0]
    st.markdown(
        f"""
        <div class="card">
            <h4>Selected Best Model: {best['Model']} (Highest F1-Score: {best['F1_Score']*100:.2f}%)</h4>
            <p style="margin-bottom:0;">
                Random Forest achieved the strongest test-set balance with <strong>{best['Accuracy']*100:.2f}%</strong>
                Accuracy, <strong>{best['Precision']*100:.2f}%</strong> Precision, <strong>{best['Recall']*100:.2f}%</strong>
                Recall, and <strong>{best['F1_Score']*100:.2f}%</strong> F1-score across 656 test samples.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Model Comparison Table")
    disp = comp_df[["Model", "Accuracy", "Precision", "Recall", "F1_Score", "TN", "FP", "FN", "TP"]].copy()
    for col in ["Accuracy", "Precision", "Recall", "F1_Score"]:
        disp[col] = (disp[col] * 100).round(2).astype(str) + "%"
    disp = disp.rename(columns={"F1_Score": "F1-Score"})
    st.dataframe(disp, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Metric Comparison Chart")
        comp_img = CHARTS_DIR / "model_comparison.png"
        if comp_img.exists():
            st.image(str(comp_img), width="stretch")
    with c2:
        st.markdown("#### Feature Importance (Tree Models)")
        imp_img = CHARTS_DIR / "feature_importance.png"
        if imp_img.exists():
            st.image(str(imp_img), width="stretch")

    st.markdown("#### Confusion Matrices (Test Set = 656 Samples)")
    cm_img = CM_DIR / "cm_all_models.png"
    if cm_img.exists():
        st.image(str(cm_img), width="stretch")


def render_prediction() -> None:
    """Section 4: Water Quality Prediction."""
    models = load_models()
    df = load_dataset()
    medians = df.drop("Potability", axis=1).median()

    if not models:
        st.error("Trained model not found. Run `python train_model.py` first.")
        return

    c_pre, c_mod = st.columns(2)
    with c_pre:
        sample_choice = st.selectbox(
            "Sample Input Preset",
            [
                "Sample A (Test Set Potable Reading)",
                "Sample B (Test Set Non-Potable Reading)",
                "Dataset Median Defaults",
            ],
        )
    with c_mod:
        selected_model_name = st.selectbox("Selected Model", list(models.keys()))

    if sample_choice == "Sample A (Test Set Potable Reading)":
        defaults = {
            "ph": 7.27,
            "Hardness": 155.16,
            "Solids": 31161.37,
            "Chloramines": 3.18,
            "Sulfate": 244.80,
            "Conductivity": 506.01,
            "Organic_carbon": 17.39,
            "Trihalomethanes": 73.12,
            "Turbidity": 3.79,
        }
    elif sample_choice == "Sample B (Test Set Non-Potable Reading)":
        defaults = {
            "ph": 5.35,
            "Hardness": 193.81,
            "Solids": 31795.63,
            "Chloramines": 8.22,
            "Sulfate": 327.23,
            "Conductivity": 431.48,
            "Organic_carbon": 11.78,
            "Trihalomethanes": 55.82,
            "Turbidity": 3.84,
        }
    else:
        defaults = {col: float(round(medians[col], 2)) for col in medians.index}

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            ph = st.number_input("pH (0 - 14)", min_value=0.0, max_value=14.0, value=defaults["ph"], step=0.1, key=f"ph_{sample_choice}")
            chloramines = st.number_input("Chloramines (ppm)", min_value=0.0, max_value=20.0, value=defaults["Chloramines"], step=0.1, key=f"chl_{sample_choice}")
            organic_carbon = st.number_input("Organic Carbon (ppm)", min_value=0.0, max_value=40.0, value=defaults["Organic_carbon"], step=0.1, key=f"oc_{sample_choice}")
        with c2:
            hardness = st.number_input("Hardness (mg/L)", min_value=0.0, max_value=500.0, value=defaults["Hardness"], step=1.0, key=f"hard_{sample_choice}")
            sulfate = st.number_input("Sulfate (mg/L)", min_value=0.0, max_value=600.0, value=defaults["Sulfate"], step=1.0, key=f"sul_{sample_choice}")
            trihalomethanes = st.number_input("Trihalomethanes (ug/L)", min_value=0.0, max_value=150.0, value=defaults["Trihalomethanes"], step=0.5, key=f"thm_{sample_choice}")
        with c3:
            solids = st.number_input("Solids / TDS (ppm)", min_value=0.0, max_value=70000.0, value=defaults["Solids"], step=50.0, key=f"sol_{sample_choice}")
            conductivity = st.number_input("Conductivity (uS/cm)", min_value=0.0, max_value=1000.0, value=defaults["Conductivity"], step=5.0, key=f"cond_{sample_choice}")
            turbidity = st.number_input("Turbidity (NTU)", min_value=0.0, max_value=10.0, value=defaults["Turbidity"], step=0.1, key=f"turb_{sample_choice}")

        submitted = st.form_submit_button("Predict Water Quality", type="primary", width="stretch")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "ph": ph,
                    "Hardness": hardness,
                    "Solids": solids,
                    "Chloramines": chloramines,
                    "Sulfate": sulfate,
                    "Conductivity": conductivity,
                    "Organic_carbon": organic_carbon,
                    "Trihalomethanes": trihalomethanes,
                    "Turbidity": turbidity,
                }
            ]
        )

        pipeline = models[selected_model_name]
        pred_class = int(pipeline.predict(input_df)[0])

        prob_line = ""
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(input_df)[0]
            prob_line = f"Model probability — Potable: {probs[1]*100:.1f}% | Non-Potable: {probs[0]*100:.1f}%"

        if pred_class == 1:
            result_label = "Potable (Model Prediction)"
            box_cls = "result-potable"
            explanation = (
                "The entered measurements align more closely with Potable (Class 1) water patterns learned "
                "from the training dataset."
            )
        else:
            result_label = "Non-Potable (Model Prediction)"
            box_cls = "result-non-potable"
            explanation = (
                "The entered measurements align more closely with Non-Potable (Class 0) water patterns learned "
                "from the training dataset."
            )

        st.markdown(
            f"""
            <div class="{box_cls}">
                <h3 style="margin:0 0 0.35rem 0;">{result_label}</h3>
                <p style="margin:0.15rem 0;"><strong>Predicted Class:</strong> {pred_class} &nbsp;|&nbsp; <strong>Selected Model:</strong> {selected_model_name}</p>
                <p style="margin:0.15rem 0;"><strong>Explanation:</strong> {explanation}</p>
                <p style="margin:0.15rem 0; color:#475569; font-size:0.9rem;">{prob_line}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Disclaimer:</strong> This result is a machine learning prediction for preliminary screening only
            and cannot establish drinking-water safety. Always rely on certified laboratory testing for drinking-water decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_about() -> None:
    """Section 5: About Project."""
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="card">
                <h4>Project Description</h4>
                <p>
                    <strong>WALTQ – Water Quality Prediction and Analysis</strong> implements an
                    end-to-end machine learning classification system on 3,276 water quality samples. It combines
                    exploratory data analysis, leak-free median imputation inside Scikit-learn pipelines,
                    balanced model comparison, and an interactive Streamlit interface for preliminary potability screening.
                </p>
                <h4>Technologies Used</h4>
                <p style="margin-bottom:0;">
                    Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit, Joblib, Jupyter Notebook
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="card">
                <h4>Project Objectives</h4>
                <ul style="padding-left:1.15rem; margin-bottom:0;">
                    <li>Analyze chemical and physical water quality indicators and missing-value patterns.</li>
                    <li>Prevent data leakage by splitting data before median imputation and scaling.</li>
                    <li>Evaluate Logistic Regression, Decision Tree, and Random Forest using F1-score, Precision, Recall, and Confusion Matrices.</li>
                    <li>Clearly communicate dataset limitations alongside machine learning screening predictions.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    """Main application layout with clean horizontal navigation."""
    st.markdown(
        """
        <div class="topbar">
            <p class="topbar-title">WALTQ – Water Quality Prediction and Analysis</p>
            <p class="topbar-sub">Machine Learning Classification &amp; Preliminary Water Potability Screening</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Dataset Analysis",
            "Model Performance",
            "Water Quality Prediction",
            "About Project",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    if page == "Home":
        render_home()
    elif page == "Dataset Analysis":
        render_dataset_analysis()
    elif page == "Model Performance":
        render_model_performance()
    elif page == "Water Quality Prediction":
        render_prediction()
    elif page == "About Project":
        render_about()


if __name__ == "__main__":
    main()
