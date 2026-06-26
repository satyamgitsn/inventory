import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error as mae
from datetime import datetime
import holidays
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Inventory Demand Forecasting",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Inventory Demand Forecasting")
st.markdown("*Predicting stock requirements using Machine Learning across 10 stores and 50 products.*")
st.divider()

# ─────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    return df

@st.cache_data
def feature_engineering(df):
    # Date decomposition
    parts = df["date"].str.split("-", n=3, expand=True)
    df["year"]  = parts[0].astype('int')
    df["month"] = parts[1].astype('int')
    df["day"]   = parts[2].astype('int')

    # Weekend flag
    def weekend_or_weekday(year, month, day):
        d = datetime(year, month, day)
        return 1 if d.weekday() > 4 else 0

    df['weekend'] = df.apply(
        lambda x: weekend_or_weekday(x['year'], x['month'], x['day']), axis=1
    )

    # Holiday flag
    india_holidays = holidays.country_holidays('IN')
    df['holidays'] = df['date'].apply(lambda x: 1 if india_holidays.get(x) else 0)

    # Cyclical month encoding
    df['m1'] = np.sin(df['month'] * (2 * np.pi / 12))
    df['m2'] = np.cos(df['month'] * (2 * np.pi / 12))

    # Weekday
    def which_day(year, month, day):
        return datetime(year, month, day).weekday()
    df['weekday'] = df.apply(
        lambda x: which_day(x['year'], x['month'], x['day']), axis=1
    )

    df.drop('date', axis=1, inplace=True)
    return df

@st.cache_resource
def train_models(df):
    df_clean = df[df['sales'] < 140].copy()
    features = df_clean.drop(['sales', 'year'], axis=1)
    target   = df_clean['sales'].values

    X_train, X_val, Y_train, Y_val = train_test_split(
        features, target, test_size=0.05, random_state=22
    )

    scaler  = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)

    models = {
        "Linear Regression": LinearRegression(),
        "Lasso":             Lasso(),
        "Ridge":             Ridge(),
        "XGBoost":           XGBRegressor(n_estimators=100, random_state=22),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_s, Y_train)
        train_mae = mae(Y_train, model.predict(X_train_s))
        val_mae   = mae(Y_val,   model.predict(X_val_s))
        results[name] = {
            "model": model,
            "train_mae": round(train_mae, 4),
            "val_mae":   round(val_mae,   4),
        }

    return results, scaler, features.columns.tolist()

# ─────────────────────────────────────────────
# SIDEBAR — Upload Data
# ─────────────────────────────────────────────
st.sidebar.header("📂 Upload Dataset")
uploaded = st.sidebar.file_uploader(
    "Upload train.csv (from GFG link)", type=["csv"]
)
st.sidebar.markdown(
    "[⬇️ Download Dataset](https://media.geeksforgeeks.org/wp-content/uploads/20250321170426512464/train.csv)"
)

if uploaded is None:
    st.info("👈 Please upload the **train.csv** file using the sidebar to get started.")
    st.markdown("""
    ### How to get the dataset:
    1. Click the download link in the sidebar
    2. Save the file as `train.csv`
    3. Upload it using the file uploader

    ### What this app does:
    - Loads and explores the retail sales dataset
    - Engineers temporal & cyclical features
    - Trains 4 ML regression models
    - Lets you predict demand for any store/product/date
    """)
    st.stop()

# ─────────────────────────────────────────────
# LOAD + ENGINEER
# ─────────────────────────────────────────────
with st.spinner("Loading and engineering features..."):
    raw_df = load_data(uploaded)
    df     = feature_engineering(raw_df.copy())

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Data Overview",
    "🔍 EDA",
    "🤖 Model Training",
    "🎯 Predict Demand"
])

# ───────── TAB 1: DATA OVERVIEW ─────────
with tab1:
    st.subheader("Raw Dataset")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", f"{raw_df.shape[0]:,}")
    col2.metric("Unique Stores", raw_df['store'].nunique())
    col3.metric("Unique Items", raw_df['item'].nunique())

    st.dataframe(raw_df.head(10), use_container_width=True)

    st.subheader("After Feature Engineering")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe(), use_container_width=True)

# ───────── TAB 2: EDA ─────────
with tab2:
    st.subheader("Average Sales by Feature")

    features_to_plot = ['store', 'year', 'month', 'weekday', 'weekend', 'holidays']
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    fig.suptitle("Average Sales by Feature Group", fontsize=14, fontweight='bold')

    for i, col in enumerate(features_to_plot):
        ax = axes[i // 3][i % 3]
        df.groupby(col).mean(numeric_only=True)['sales'].plot.bar(ax=ax, color='steelblue')
        ax.set_title(f"By {col.title()}")
        ax.set_xlabel("")
        ax.set_ylabel("Avg Sales")

    plt.tight_layout()
    st.pyplot(fig)

    st.divider()
    st.subheader("Sales Trend by Day of Month")
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    df.groupby('day').mean(numeric_only=True)['sales'].plot(ax=ax2, color='darkorange', linewidth=2)
    ax2.set_title("Average Sales vs Day of Month")
    ax2.set_xlabel("Day")
    ax2.set_ylabel("Avg Sales")
    st.pyplot(fig2)

    st.divider()
    st.subheader("Sales Distribution & Outlier Detection")
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12, 4))
    sb.histplot(df['sales'], kde=True, ax=ax3a, color='teal')
    ax3a.set_title("Distribution of Sales (right-skewed)")
    sb.boxplot(y=df['sales'], ax=ax3b, color='coral')
    ax3b.set_title("Box Plot — outliers above ~140")
    st.pyplot(fig3)

    st.divider()
    st.subheader("Simple Moving Average (30-day, Year 2013)")
    data_2013 = df[df['year'] == 2013].copy()
    if not data_2013.empty:
        sma = data_2013['sales'].rolling(30).mean()
        fig4, ax4 = plt.subplots(figsize=(14, 5))
        data_2013['sales'].reset_index(drop=True).plot(ax=ax4, alpha=0.5, label='Daily Sales')
        sma.reset_index(drop=True).plot(ax=ax4, linewidth=2, color='red', label='30-day SMA')
        ax4.legend()
        ax4.set_title("Daily Sales vs 30-Day Moving Average (2013)")
        st.pyplot(fig4)

    st.divider()
    st.subheader("Correlation Heatmap (features with r > 0.8)")
    fig5, ax5 = plt.subplots(figsize=(8, 6))
    corr_mask = df.corr(numeric_only=True) > 0.8
    sb.heatmap(corr_mask, annot=True, cbar=False, ax=ax5, cmap='Blues')
    ax5.set_title("High Correlation Features (>0.8)")
    st.pyplot(fig5)

# ───────── TAB 3: MODEL TRAINING ─────────
with tab3:
    st.subheader("Train & Compare Models")
    st.markdown("Training **Linear Regression, Lasso, Ridge, and XGBoost** on 95% of data...")

    with st.spinner("Training models — this may take 1–2 minutes..."):
        results, scaler, feature_cols = train_models(df)

    st.success("✅ Models trained successfully!")

    # Results table
    result_data = []
    for name, res in results.items():
        result_data.append({
            "Model": name,
            "Train MAE": res["train_mae"],
            "Validation MAE": res["val_mae"],
        })

    result_df = pd.DataFrame(result_data).sort_values("Validation MAE")
    st.dataframe(result_df.reset_index(drop=True), use_container_width=True)

    # Bar chart of validation MAE
    fig6, ax6 = plt.subplots(figsize=(8, 4))
    bars = ax6.bar(result_df["Model"], result_df["Validation MAE"], color=['#4C72B0','#DD8452','#55A868','#C44E52'])
    ax6.set_title("Validation MAE by Model (lower is better)")
    ax6.set_ylabel("MAE")
    for bar, val in zip(bars, result_df["Validation MAE"]):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 str(val), ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig6)

    best = result_df.iloc[0]["Model"]
    st.success(f"🏆 Best Model: **{best}** with lowest Validation MAE of **{result_df.iloc[0]['Validation MAE']}**")

# ───────── TAB 4: PREDICT ─────────
with tab4:
    st.subheader("🎯 Predict Demand for a Specific Store & Item")

    with st.spinner("Preparing predictor..."):
        results_pred, scaler_pred, feature_cols_pred = train_models(df)
        best_model = results_pred["XGBoost"]["model"]

    col_a, col_b = st.columns(2)
    with col_a:
        store_id = st.selectbox("Store Number", list(range(1, 11)))
        item_id  = st.selectbox("Item Number",  list(range(1, 51)))

    with col_b:
        pred_date = st.date_input("Prediction Date", value=datetime(2018, 1, 15))

    if st.button("🔮 Predict Demand", type="primary"):
        y   = pred_date.year
        mo  = pred_date.month
        d   = pred_date.day
        wd  = datetime(y, mo, d).weekday()
        we  = 1 if wd > 4 else 0
        india_holidays = holidays.country_holidays('IN')
        hol = 1 if india_holidays.get(str(pred_date)) else 0
        m1  = np.sin(mo * (2 * np.pi / 12))
        m2  = np.cos(mo * (2 * np.pi / 12))

        # Feature order: store, item, month, day, weekend, holidays, m1, m2, weekday
        input_data = pd.DataFrame([[store_id, item_id, mo, d, we, hol, m1, m2, wd]],
                                   columns=feature_cols_pred)
        input_scaled = scaler_pred.transform(input_data)
        prediction   = best_model.predict(input_scaled)[0]

        st.divider()
        col_r1, col_r2, col_r3 = st.columns(3)
        col_r1.metric("Predicted Demand (units)", f"{max(0, round(prediction))}")
        col_r2.metric("Store", store_id)
        col_r3.metric("Item", item_id)

        day_names = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        st.info(f"📅 {pred_date.strftime('%B %d, %Y')} is a **{day_names[wd]}**"
                + (" (Weekend)" if we else " (Weekday)")
                + (" | 🎉 Holiday" if hol else ""))

    st.divider()
    st.subheader("Bulk Forecast — Next 30 Days")
    store_bulk = st.selectbox("Select Store for Forecast", list(range(1, 11)), key="bulk_store")
    item_bulk  = st.selectbox("Select Item for Forecast",  list(range(1, 51)), key="bulk_item")
    start_date = st.date_input("Start Date", value=datetime(2018, 1, 1), key="bulk_date")

    if st.button("📈 Generate 30-Day Forecast"):
        india_holidays = holidays.country_holidays('IN')
        forecasts = []
        for i in range(30):
            fd  = pd.Timestamp(start_date) + pd.Timedelta(days=i)
            y, mo, d = fd.year, fd.month, fd.day
            wd  = fd.weekday()
            we  = 1 if wd > 4 else 0
            hol = 1 if india_holidays.get(str(fd.date())) else 0
            m1  = np.sin(mo * (2 * np.pi / 12))
            m2  = np.cos(mo * (2 * np.pi / 12))
            row = [store_bulk, item_bulk, mo, d, we, hol, m1, m2, wd]
            forecasts.append(row)

        forecast_df = pd.DataFrame(forecasts, columns=feature_cols_pred)
        forecast_scaled = scaler_pred.transform(forecast_df)
        preds = best_model.predict(forecast_scaled)
        preds = np.clip(np.round(preds), 0, None)

        dates = [pd.Timestamp(start_date) + pd.Timedelta(days=i) for i in range(30)]
        result_forecast = pd.DataFrame({"Date": dates, "Predicted Sales": preds.astype(int)})

        fig7, ax7 = plt.subplots(figsize=(12, 4))
        ax7.plot(result_forecast["Date"], result_forecast["Predicted Sales"],
                 marker='o', linewidth=2, color='steelblue', markersize=4)
        ax7.fill_between(result_forecast["Date"], result_forecast["Predicted Sales"],
                         alpha=0.15, color='steelblue')
        ax7.set_title(f"30-Day Demand Forecast — Store {store_bulk}, Item {item_bulk}")
        ax7.set_xlabel("Date")
        ax7.set_ylabel("Predicted Units")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig7)

        st.dataframe(result_forecast.set_index("Date"), use_container_width=True)
        st.metric("Total Forecasted Units (30 days)", int(result_forecast["Predicted Sales"].sum()))

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.divider()
st.markdown(
    "Built with ❤️ using **Streamlit + XGBoost + Scikit-learn** | "
    "Dataset: [GeeksforGeeks](https://www.geeksforgeeks.org/machine-learning/inventory-demand-forecasting-using-machine-learning-python/)"
)