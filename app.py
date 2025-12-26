# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_squared_error
import joblib
import os

# Optional models
try:
    import xgboost as xgb
except:
    xgb = None
try:
    import lightgbm as lgb
except:
    lgb = None

# ------------------------
# CONFIG
# ------------------------
st.set_page_config(page_title="AI Job Market — YUVA Project", layout="wide")
DATA_PATH = r"C:\Users\91768\OneDrive\Desktop\Yuva_Project\ai_job_analysis\ai_job_dataset_final.csv"
MODEL_PATH = "ml_salary_model.joblib"

# ------------------------
# Helper functions
# ------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    return df

def prepare_skills_matrix(series_of_skillstrings, top_n=30):
    s = series_of_skillstrings.fillna("").astype(str)
    tokenized = s.str.split(",").apply(lambda lst: [x.strip().lower() for x in lst if x and x.strip() != ""])
    all_skills = [skill for sub in tokenized for skill in sub]
    most_common = pd.Series(all_skills).value_counts().head(top_n).index.tolist()
    out = pd.DataFrame(0, index=s.index, columns=[f"skill__{k}" for k in most_common])
    for i, skills in enumerate(tokenized):
        for sk in skills:
            sk = sk.lower()
            if sk in most_common:
                out.at[i, f"skill__{sk}"] = 1
    return out

def clean_and_prepare(df):
    df = df.copy()
    if "salary_usd" in df.columns:
        df['salary_usd'] = pd.to_numeric(df['salary_usd'], errors='coerce')
        df['salary_usd'] = df['salary_usd'].fillna(df['salary_usd'].median())
    df.dropna(subset=[c for c in ['job_title','company_location'] if c in df.columns], inplace=True)
    if 'posting_date' in df.columns:
        df['posting_date'] = pd.to_datetime(df['posting_date'], errors='coerce')
        df['posting_month'] = df['posting_date'].dt.to_period('M').astype(str)
    return df

def get_feature_names(preprocessor, X_train):
    """Get feature names after ColumnTransformer"""
    output_features = []

    for name, transformer, cols in preprocessor.transformers_:
        if transformer == 'passthrough':
            output_features.extend([c for c in X_train.columns if c not in sum([c for _,_,c in preprocessor.transformers_ if c is not 'drop'], [])])
        elif hasattr(transformer, 'get_feature_names_out'):
            output_features.extend(transformer.get_feature_names_out(cols))
        elif transformer == 'drop':
            continue
        else:
            output_features.extend(cols)
    return output_features

# ------------------------
# Load data
# ------------------------
if not os.path.exists(DATA_PATH):
    st.error(f"Dataset not found at: {DATA_PATH}")
    st.stop()

df_raw = load_data(DATA_PATH)
df = clean_and_prepare(df_raw)

# ------------------------
# Sidebar: global controls
# ------------------------
st.sidebar.title("Controls")
page = st.sidebar.radio("Navigate", ["Home", "Exploratory Data Analysis", "ML Model"])

# ------------------------
# Home Page
# ------------------------
if page == "Home":
    st.title("AI Job Market Analysis — YUVA Project")
    st.markdown(
        f"This dashboard displays exploratory analysis and ML models to predict AI job salaries.\n**Dataset path:** `{DATA_PATH}`"
    )
    st.header("Dataset preview")
    st.dataframe(df.head(50))
    st.markdown("---")
    st.write("Quick summary statistics:")
    st.write(df[['salary_usd']].describe())

# ------------------------
# EDA Page
# ------------------------
elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")

    # Filters
    st.sidebar.header("Filters (EDA)")
    locations = st.sidebar.multiselect(
        "Company locations",
        options=sorted(df['company_location'].dropna().unique()),
        default=sorted(df['company_location'].dropna().unique())[:6]
    )
    industries = None
    if 'industry' in df.columns:
        industries = st.sidebar.multiselect(
            "Industry",
            options=sorted(df['industry'].dropna().unique()),
            default=sorted(df['industry'].dropna().unique())[:6]
        )

    df_eda = df.copy()
    if locations:
        df_eda = df_eda[df_eda['company_location'].isin(locations)]
    if industries:
        df_eda = df_eda[df_eda['industry'].isin(industries)]

    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Jobs", int(df_eda.shape[0]))
    col2.metric("Median Salary (USD)", int(df_eda['salary_usd'].median()))
    col3.metric("Mean Salary (USD)", int(df_eda['salary_usd'].mean()))
    col4.metric("Unique Locations", int(df_eda['company_location'].nunique()))

    st.markdown("---")
    # Salary distribution
    st.subheader("Salary distribution")
    fig, ax = plt.subplots(figsize=(8,4))
    sns.histplot(df_eda['salary_usd'], bins=40, kde=True, ax=ax)
    st.pyplot(fig)

    # Boxplot by experience level
    if 'experience_level' in df_eda.columns:
        st.subheader("Salary by Experience Level")
        fig2, ax2 = plt.subplots(figsize=(8,4))
        sns.boxplot(x='experience_level', y='salary_usd', data=df_eda, ax=ax2)
        st.pyplot(fig2)

    # Top countries by avg salary
    st.subheader("Top countries by average salary")
    top_country = df_eda.groupby('company_location')['salary_usd'].mean().nlargest(10)
    fig3 = px.bar(
        x=top_country.values, y=top_country.index, orientation='h',
        labels={'x':'Average Salary (USD)','y':'Country'}, title="Top 10 Countries"
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Skills bar
    if 'required_skills' in df_eda.columns:
        st.subheader("Top skills demand")
        skills_df = prepare_skills_matrix(df_eda['required_skills'], top_n=20).sum().sort_values(ascending=False).rename_axis('skill').reset_index(name='count')
        skills_df['skill'] = skills_df['skill'].str.replace('skill__','')
        fig4 = px.bar(skills_df, x='count', y='skill', orientation='h', title="Top Skills", labels={'count':'Job Count','skill':'Skill'})
        st.plotly_chart(fig4, use_container_width=True)

    # Animated salary trend
    if 'posting_month' in df_eda.columns:
        st.subheader("Animated: Average Salary trend by country over time")
        agg = df_eda.groupby(['posting_month','company_location'])['salary_usd'].mean().reset_index()
        top_countries_overall = agg.groupby('company_location')['salary_usd'].mean().nlargest(8).index.tolist()
        agg = agg[agg['company_location'].isin(top_countries_overall)]
        fig5 = px.bar(
            agg, x='company_location', y='salary_usd', color='company_location',
            animation_frame='posting_month', range_y=[0, agg['salary_usd'].max()*1.1],
            title="Average salary by country (animated)"
        )
        st.plotly_chart(fig5, use_container_width=True)

    st.markdown("---")
    st.write("Filtered data sample:")
    st.dataframe(df_eda.head(200))

# ------------------------
# ML Page
# ------------------------
elif page == "ML Model":
    st.title("ML: Salary Prediction")
    st.markdown("Choose a model to predict AI job salaries.")

    # Required columns
    required_cols = ['salary_usd', 'years_experience', 'company_location', 'job_title']
    for c in required_cols:
        if c not in df.columns:
            st.error(f"Column `{c}` is missing. Cannot train model.")
            st.stop()

    # Features
    X_base = df[['years_experience','company_location','job_title']].copy()
    skills_mat = prepare_skills_matrix(df['required_skills'], top_n=30)
    X = pd.concat([X_base.reset_index(drop=True), skills_mat.reset_index(drop=True)], axis=1)
    y = df['salary_usd'].values

    st.write("Feature shape:", X.shape)

    # Split
    test_size = st.slider("Test set size (%)", min_value=10, max_value=40, value=20, step=5)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100.0, random_state=42)

    # Preprocessor
    cat_cols = ['company_location','job_title']
    num_cols = ['years_experience']
    preprocessor = ColumnTransformer(transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ('num', StandardScaler(), num_cols),
    ], remainder='passthrough')

    # Model selection
    model_choice = st.selectbox("Choose ML Model", ["Random Forest", "AdaBoost", "Gradient Boosting", "XGBoost", "LightGBM"])
    st.write(f"Selected model: {model_choice}")

    if model_choice == "Random Forest":
        model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    elif model_choice == "AdaBoost":
        model = AdaBoostRegressor(n_estimators=200, random_state=42)
    elif model_choice == "Gradient Boosting":
        model = GradientBoostingRegressor(n_estimators=200, random_state=42)
    elif model_choice == "XGBoost":
        if xgb:
            model = xgb.XGBRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        else:
            st.error("XGBoost not installed")
            st.stop()
    elif model_choice == "LightGBM":
        if lgb:
            model = lgb.LGBMRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        else:
            st.error("LightGBM not installed")
            st.stop()

    # Pipeline
    pipeline = Pipeline(steps=[('pre', preprocessor), ('model', model)])
    st.write("Training model...")
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, MODEL_PATH)
    st.success(f"Model trained and saved to `{MODEL_PATH}`")

    # Evaluate
    preds = pipeline.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    st.write(f"Test MSE: {mse:.2f} (RMSE: {np.sqrt(mse):.2f})")

    # Feature importance
    st.subheader("Feature Importance")
    try:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_names = get_feature_names(preprocessor, X_train)
            fi_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
            fi_df = fi_df.sort_values('importance', ascending=False).head(20)
            fig_fi = px.bar(fi_df, x='importance', y='feature', orientation='h', title="Top 20 Features")
            st.plotly_chart(fig_fi, use_container_width=True)
    except Exception as e:
        st.write("Could not compute feature importance:", e)

    # Interactive prediction
    st.markdown("### Predict salary for a custom vacancy")
    with st.form("predict_form"):
        years = st.number_input("Years of experience", min_value=0, max_value=50, value=2)
        location = st.selectbox("Company location", options=sorted(df['company_location'].dropna().unique()))
        job_title = st.selectbox("Job title (choose closest)", options=sorted(df['job_title'].dropna().unique())[:200])
        top_sk = [c.replace('skill__','') for c in skills_mat.columns]
        chosen_skills = st.multiselect("Select skills (from top set)", options=top_sk, default=top_sk[:3])
        submitted = st.form_submit_button("Predict")

    if submitted:
        row = {'years_experience': years, 'company_location': location, 'job_title': job_title}
        for sk in top_sk:
            row[f"skill__{sk}"] = 1 if sk in chosen_skills else 0
        row_df = pd.DataFrame([row])
        estimated = pipeline.predict(row_df)[0]
        st.success(f"Estimated Salary: ${estimated:,.2f}")

    # Download model
    with open(MODEL_PATH, "rb") as f:
        st.download_button("Download trained model (.joblib)", data=f, file_name=MODEL_PATH)
