import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error
from preprocessing import load_and_clean_data


st.title("📊 Predictive Analytics Dashboard")

# Upload dataset
uploaded_file = st.file_uploader("Upload your historical dataset (CSV)", type=["csv"])
if uploaded_file:
    data = load_and_clean_data(uploaded_file)
    st.write("### Raw Data Preview")
    st.dataframe(data.head())

    # Train-test split
    train = data[:-12]
    test = data[-12:]

    # Fit ARIMA model
    model = ARIMA(train['Value'], order=(5,1,0))
    model_fit = model.fit()

    # Forecast
    forecast = model_fit.forecast(steps=12)

    # Evaluate
    mae = mean_absolute_error(test['Value'], forecast)
    st.write(f"**Mean Absolute Error:** {mae:.2f}")

    # Visualization
    fig, ax = plt.subplots()
    ax.plot(train['Date'], train['Value'], label='Train')
    ax.plot(test['Date'], test['Value'], label='Test')
    ax.plot(test['Date'], forecast, label='Forecast')
    ax.legend()
    st.pyplot(fig)
