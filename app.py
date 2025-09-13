import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import mplfinance as mpf
import time
import os

# --- Data and Model Loading ---

@st.cache_data
def load_data():
    """Loads forex data from a CSV file and performs initial processing."""
    try:
        df = pd.read_csv('forex.csv')
        
        # Check for common date column names
        date_col = None
        for col in ['Date', 'date', 'DATE', 'Timestamp', 'timestamp']:
            if col in df.columns:
                date_col = col
                break
        
        if date_col:
            df.set_index(date_col, inplace=True)
            df.index = pd.to_datetime(df.index)
        else:
            st.error("Error: 'forex.csv' does not contain a recognizable date column ('Date', 'date', 'Timestamp', etc.).")
            return None

        # Check if necessary columns exist
        required_cols = ['open', 'high', 'low', 'close', 'slug', 'currency']
        if not all(col in df.columns for col in required_cols):
            st.error(f"The 'forex.csv' file is missing required columns: {required_cols}")
            return None

        return df
    except FileNotFoundError:
        st.error("Error: 'forex.csv' not found. Please upload the file to the same directory.")
        return None
    except Exception as e:
        st.error(f"An error occurred while loading the data: {e}")
        return None

def find_models(directory="."):
    """Finds all .pkl model files in a given directory."""
    return [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".pkl")]

@st.cache_resource
def load_models():
    """Loads a dictionary of trained models from joblib files."""
    models = {}
    model_files = find_models()
    
    if not model_files:
        st.warning("No model files found (`.pkl`). Please make sure your models are in the same directory.")

    for file_path in model_files:
        try:
            model_name = os.path.basename(file_path).split('.')[0]
            # Skip the specific problematic model file
            if model_name == 'currency_model':
                continue
            models[model_name] = joblib.load(file_path)
        except Exception as e:
            st.error(f"An error occurred while loading {os.path.basename(file_path)}: {e}")
    
    return models

# --- Page Functions ---

def dashboard_page(df):
    """Renders the main dashboard page with visualizations."""
    st.header("1. Historical Forex Data Visualization")
    currency_pair = st.selectbox(
        "Select Currency Pair", 
        df['slug'].unique()
    )
    timeframe = st.selectbox(
        "Select Timeframe", 
        ["Daily", "Hourly", "4-Hour"]
    )
    
    st.write(f"Displaying the last 90 days of **{currency_pair}** data.")

    df_filtered = df[df['slug'] == currency_pair]
    
    if not df_filtered.empty:
        # mplfinance requires specific column names and format
        df_mplf = df_filtered.tail(90).copy()
        df_mplf.columns = [col.capitalize() for col in df_mplf.columns]
        
        fig, ax = mpf.plot(
            df_mplf,
            type='candle',
            style='yahoo',
            title=f'{currency_pair} Candlestick Chart ({timeframe})',
            ylabel='Price',
            volume=False, # Volume column not present in forex.csv
            mav=(10, 20),
            figsize=(12, 6),
            returnfig=True
        )
        st.pyplot(fig)
    else:
        st.warning("No data available for the selected currency pair.")
    
    st.markdown("---")
    st.header("Conclusion")
    st.markdown("""
        This project successfully demonstrates the application of Machine Learning for forex rate prediction. 
        By integrating models into this Streamlit dashboard, users can explore data, compare models, and 
        visualize predictions, bridging the gap between raw financial data and actionable insights.
        With further optimization and real-time data integration, this tool can become a valuable 
        decision-support system for traders and analysts.
    """)

def data_overview_page(df):
    """Renders the data overview page."""
    st.header("Dataset Overview")

    st.subheader("Data Preview")
    st.write(f"Displaying the first 5 rows of the dataset. Total rows: **{len(df)}**")
    st.dataframe(df.head())

    st.subheader("Descriptive Statistics")
    st.write(df.describe())
    
    st.subheader("Correlation Heatmap")
    numeric_df = df.select_dtypes(include=np.number)
    if not numeric_df.empty:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=ax)
        ax.set_title("Feature Correlation Heatmap")
        st.pyplot(fig)
    else:
        st.info("No numeric data to generate a correlation heatmap.")

def prediction_page(df, models):
    """Renders the prediction page."""
    st.title("🤖 Predict Currency")
    st.markdown("Use the form below to get a live prediction from your trained models.")

    if not models:
        st.warning("⚠️ No models found. Please upload `.pkl` model files to the same directory.")
        return

    model_names = list(models.keys())
    selected_model_name = st.selectbox("Select Model", model_names)
    model = models[selected_model_name]
    st.info(f"Model selected: **{selected_model_name.replace('_', ' ').title()}**")

    st.subheader("Enter Features to Predict Currency")

    col1, col2 = st.columns(2)
    with col1:
        high = st.number_input("High", value=df['high'].mean())
        low = st.number_input("Low", value=df['low'].mean())
        open_ = st.number_input("Open", value=df['open'].mean())
    with col2:
        close = st.number_input("Close", value=df['close'].mean())
        
    slug = st.selectbox(
        "Slug", 
        df["slug"].unique()
    )
    
    date_input = st.date_input("Date", pd.to_datetime("today"))

    if st.button("Predict"):
        try:
            # Find the currency name for the selected slug
            currency_name = df[df['slug'] == slug]['currency'].iloc[0]
            
            X_new = pd.DataFrame([{
                "high": high, "low": low, "open": open_, "close": close,
                "slug": slug, "date": pd.to_datetime(date_input)
            }])

            # Process date into numeric features
            X_new["Year"] = X_new["date"].dt.year
            X_new["Month"] = X_new["date"].dt.month
            X_new["Day"] = X_new["date"].dt.day
            X_new["DayOfWeek"] = X_new["date"].dt.dayofweek
            X_new = X_new.drop(columns=["date"])

            # Align features with model
            if hasattr(model, "feature_names_in_"):
                model_features = list(model.feature_names_in_)
                
                # Handle one-hot encoded features
                if 'slug' in X_new.columns:
                    X_new = pd.get_dummies(X_new, columns=['slug'], drop_first=True, dtype=int)
                
                # Ensure all model features are present, with 0 for missing ones
                for col in model_features:
                    if col not in X_new.columns:
                        X_new[col] = 0
                X_new = X_new[model_features]

            # Predict
            pred = model.predict(X_new)[0]
            st.success(f"💹 Predicted Closing Price for {slug} ({currency_name}): {pred:.5f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.exception(e) # Show detailed error for debugging

def insights_page(df, models):
    """Renders the insights page with model comparison and feature importance."""
    st.header("Model Performance & Insights")
    


    if not models:
        st.warning("⚠️ No models found. Cannot provide insights.")
        return

    # User-provided accuracy data
    user_accuracies = {
        'Random Forest': 0.9999999837600693, 
        'Bagging Regressor': 0.9999999927192398, 
        'Gradient Boosting': 0.9703977514054812, 
        'CatBoost': 0.9987857591185716, 
        'XGBoost': 0.9999969320954113
    }

    st.subheader("Provided Model Accuracies")
    accuracy_df = pd.DataFrame.from_dict(user_accuracies, orient='index', columns=['Accuracy'])
    st.dataframe(accuracy_df.style.format({'Accuracy': '{:.5f}'}))

   
# --- Main App Logic ---
def run_app():
    """The main function to run the Streamlit app."""
    st.set_page_config(
        page_title="ForexCast AI 💹",
        page_icon="💹",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.title("ForexCast AI 💹 – Smarter Predictions, Sharper Trades")
    st.markdown("""
        <style>
            .st-emotion-cache-18ni7ap {
                background-color: #f0f2f6;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            }
            .st-metric {
                border-radius: 10px;
                box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
                padding: 15px;
            }
            .st-subheader {
                color: #2e8b57;
            }
        </style>
    """, unsafe_allow_html=True)

    df = load_data()
    models = load_models()

    if df is None:
        return
    
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["📊 Dashboard", "📈 Data Overview", "🤖 Prediction", "💡 Insights"])

    if page == "📊 Dashboard":
        dashboard_page(df)
    elif page == "📈 Data Overview":
        data_overview_page(df)
    elif page == "🤖 Prediction":
        prediction_page(df, models)
    elif page == "💡 Insights":
        insights_page(df, models)

if __name__ == '__main__':
    run_app()
