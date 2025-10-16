import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide"
)

# Title and description
st.title("📈 Stock Price Prediction Dashboard")
st.caption("AI-Powered Stock Forecasting with Explainability using LSTM & Feature Analysis")

# Sidebar for user inputs
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Stock ticker input
    ticker = st.text_input("Enter Stock Ticker", value="AAPL", help="e.g., AAPL, GOOGL, MSFT")
    
    # Date range
    st.subheader("Date Range")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*2)
    
    st.write(f"From: {start_date.strftime('%Y-%m-%d')}")
    st.write(f"To: {end_date.strftime('%Y-%m-%d')}")
    
    # Prediction days
    prediction_days = st.slider("Days to Predict", 1, 30, 7)
    
    # Model parameters
    with st.expander("🔧 Advanced Settings"):
        lookback_days = st.slider("Lookback Period (days)", 30, 90, 60)
        epochs = st.slider("Training Epochs", 10, 50, 20)
    
    # Load data button
    load_button = st.button("🔍 Load & Predict", type="primary")

# Function to create sequences for LSTM
def create_sequences(data, lookback):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

# Function to build LSTM model
def build_lstm_model(lookback):
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# Main content area
if load_button:
    with st.spinner(f"Loading {ticker} data..."):
        try:
            # Download stock data
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)
            
            if df.empty:
                st.error(f"No data found for ticker: {ticker}")
            else:
                # Flatten multi-index columns if they exist
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                
                st.success(f"✅ Loaded {len(df)} days of data for {ticker}")
                
                # Display raw data
                st.subheader("📊 Historical Data")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    current_price = float(df['Close'].iloc[-1])
                    st.metric("Current Price", f"${current_price:.2f}")
                with col2:
                    prev_price = float(df['Close'].iloc[-2])
                    change = current_price - prev_price
                    st.metric("Daily Change", f"${change:.2f}", f"{(change/prev_price*100):.2f}%")
                with col3:
                    highest = float(df['High'].max())
                    st.metric("Highest", f"${highest:.2f}")
                with col4:
                    lowest = float(df['Low'].min())
                    st.metric("Lowest", f"${lowest:.2f}")
                
                # Plot historical prices
                st.subheader("📉 Price History")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df.index, 
                    y=df['Close'], 
                    mode='lines',
                    name='Historical Price',
                    line=dict(color='#1f77b4', width=2)
                ))
                fig.update_layout(
                    xaxis_title="Date",
                    yaxis_title="Price ($)",
                    hovermode='x unified',
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Prepare data for LSTM
                st.subheader("🤖 Training LSTM Model")
                
                with st.spinner(f"Training model with {epochs} epochs..."):
                    # Scale data
                    scaler = MinMaxScaler(feature_range=(0, 1))
                    scaled_data = scaler.fit_transform(df['Close'].values.reshape(-1, 1))
                    
                    # Create sequences
                    X, y = create_sequences(scaled_data, lookback_days)
                    
                    # Reshape for LSTM
                    X = X.reshape(X.shape[0], X.shape[1], 1)
                    
                    # Split data
                    train_size = int(len(X) * 0.8)
                    X_train, X_test = X[:train_size], X[train_size:]
                    y_train, y_test = y[:train_size], y[train_size:]
                    
                    # Build and train model
                    model = build_lstm_model(lookback_days)
                    
                    progress_bar = st.progress(0)
                    for epoch in range(epochs):
                        model.fit(X_train, y_train, epochs=1, batch_size=32, verbose=0)
                        progress_bar.progress((epoch + 1) / epochs)
                    
                    st.success(f"✅ Model trained successfully!")
                    
                    # Make predictions on test set
                    predictions = model.predict(X_test)
                    predictions = scaler.inverse_transform(predictions)
                    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
                    
                    # Calculate accuracy metrics
                    mse = np.mean((predictions - y_test_actual) ** 2)
                    rmse = np.sqrt(mse)
                    mape = np.mean(np.abs((y_test_actual - predictions) / y_test_actual)) * 100
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("RMSE", f"${rmse:.2f}")
                    with col2:
                        st.metric("MAPE", f"{mape:.2f}%")
                    with col3:
                        accuracy = max(0, 100 - mape)
                        st.metric("Accuracy", f"{accuracy:.2f}%")
                    
                    # Plot predictions vs actual
                    st.subheader("📊 Model Performance")
                    
                    test_dates = df.index[train_size + lookback_days:]
                    
                    fig2 = go.Figure()
                    fig2.add_trace(go.Scatter(
                        x=test_dates,
                        y=y_test_actual.flatten(),
                        mode='lines',
                        name='Actual Price',
                        line=dict(color='blue', width=2)
                    ))
                    fig2.add_trace(go.Scatter(
                        x=test_dates,
                        y=predictions.flatten(),
                        mode='lines',
                        name='Predicted Price',
                        line=dict(color='red', width=2, dash='dash')
                    ))
                    fig2.update_layout(
                        xaxis_title="Date",
                        yaxis_title="Price ($)",
                        hovermode='x unified',
                        height=400
                    )
                    st.plotly_chart(fig2, use_container_width=True)
                    
                    # Future predictions
                    st.subheader(f"🔮 {prediction_days}-Day Price Forecast")
                    
                    # Get last lookback_days for prediction
                    last_sequence = scaled_data[-lookback_days:]
                    future_predictions = []
                    
                    current_sequence = last_sequence.copy()
                    
                    for _ in range(prediction_days):
                        current_sequence_reshaped = current_sequence.reshape(1, lookback_days, 1)
                        next_pred = model.predict(current_sequence_reshaped, verbose=0)
                        future_predictions.append(next_pred[0, 0])
                        current_sequence = np.append(current_sequence[1:], next_pred)
                    
                    # Inverse transform predictions
                    future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))
                    
                    # Create future dates
                    last_date = df.index[-1]
                    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=prediction_days)
                    
                    # Display future predictions
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Predicted Price (Day 1)", f"${future_predictions[0][0]:.2f}")
                        pred_change = future_predictions[0][0] - current_price
                        st.metric("Expected Change", f"${pred_change:.2f}", f"{(pred_change/current_price*100):.2f}%")
                    with col2:
                        st.metric(f"Predicted Price (Day {prediction_days})", f"${future_predictions[-1][0]:.2f}")
                        total_change = future_predictions[-1][0] - current_price
                        st.metric(f"Total Expected Change", f"${total_change:.2f}", f"{(total_change/current_price*100):.2f}%")
                    
                    # Plot future predictions
                    fig3 = go.Figure()
                    
                    # Historical data
                    fig3.add_trace(go.Scatter(
                        x=df.index[-60:],
                        y=df['Close'].values[-60:],
                        mode='lines',
                        name='Historical',
                        line=dict(color='blue', width=2)
                    ))
                    
                    # Future predictions
                    fig3.add_trace(go.Scatter(
                        x=future_dates,
                        y=future_predictions.flatten(),
                        mode='lines+markers',
                        name='Forecast',
                        line=dict(color='green', width=2, dash='dash'),
                        marker=dict(size=8)
                    ))
                    
                    fig3.update_layout(
                        xaxis_title="Date",
                        yaxis_title="Price ($)",
                        hovermode='x unified',
                        height=400
                    )
                    st.plotly_chart(fig3, use_container_width=True)
                    
                    # Prediction table
                    with st.expander("📋 View Detailed Predictions"):
                        pred_df = pd.DataFrame({
                            'Date': future_dates,
                            'Predicted Price': future_predictions.flatten()
                        })
                        pred_df['Change from Today'] = pred_df['Predicted Price'] - current_price
                        pred_df['Change %'] = (pred_df['Change from Today'] / current_price * 100).round(2)
                        st.dataframe(pred_df, use_container_width=True)
                    
                    # Feature Importance Analysis
                    st.subheader("🔍 AI Explainability - Feature Importance")
                    st.write("Understanding which time periods most influenced the predictions")
                    
                    with st.spinner("Analyzing feature importance..."):
                        # Calculate feature importance using gradient-based approach
                        sample_size = min(20, len(X_test))
                        X_sample = X_test[-sample_size:]
                        
                        # Calculate how much each time step contributes
                        feature_importance = np.zeros(lookback_days)
                        
                        for i in range(sample_size):
                            sample = X_sample[i:i+1]
                            base_pred = model.predict(sample, verbose=0)[0][0]
                            
                            # Perturb each time step slightly and measure impact
                            for t in range(lookback_days):
                                perturbed = sample.copy()
                                perturbed[0, t, 0] *= 0.95  # 5% perturbation
                                new_pred = model.predict(perturbed, verbose=0)[0][0]
                                feature_importance[t] += abs(base_pred - new_pred)
                        
                        # Average across samples
                        feature_importance /= sample_size
                        
                        # Normalize
                        feature_importance = feature_importance / feature_importance.sum()
                        
                        # Plot Feature Importance
                        st.write("**Time Period Importance**")
                        st.write("This shows which days in the lookback period had the most impact on predictions.")
                        
                        fig_imp, ax = plt.subplots(figsize=(12, 6))
                        
                        days_back = np.arange(lookback_days, 0, -1)
                        colors = plt.cm.RdYlGn(feature_importance / feature_importance.max())
                        
                        bars = ax.bar(days_back, feature_importance, color=colors, alpha=0.8, edgecolor='black')
                        ax.set_xlabel('Days Before Prediction', fontsize=13, fontweight='bold')
                        ax.set_ylabel('Importance Score', fontsize=13, fontweight='bold')
                        ax.set_title('Which Past Days Most Influence the Prediction?', fontsize=15, fontweight='bold')
                        ax.grid(axis='y', alpha=0.3, linestyle='--')
                        
                        # Highlight top 3 most important days
                        top_3_indices = np.argsort(feature_importance)[-3:]
                        for idx in top_3_indices:
                            ax.annotate('⭐', xy=(lookback_days - idx, feature_importance[idx]), 
                                       xytext=(0, 5), textcoords='offset points', 
                                       ha='center', fontsize=16)
                        
                        st.pyplot(fig_imp)
                        
                        # Find most important periods
                        top_day_idx = np.argmax(feature_importance)
                        most_important_day = lookback_days - top_day_idx
                        
                        # Recent vs older importance
                        recent_importance = np.mean(feature_importance[:15])  # Last 15 days
                        older_importance = np.mean(feature_importance[15:])   # Older days
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Most Important Day", f"{most_important_day} days ago")
                        with col2:
                            st.metric("Recent Period Weight", f"{recent_importance*100:.1f}%")
                        with col3:
                            st.metric("Older Period Weight", f"{older_importance*100:.1f}%")
                        
                        st.info(f"""
                        **Key Insights:**
                        
                        🎯 **Most Critical Day:** The stock price from **{most_important_day} days ago** had the 
                        strongest influence on predictions.
                        
                        📊 **Pattern Recognition:** 
                        - Recent days (last 15): **{recent_importance*100:.1f}%** of total influence
                        - Older days (15+): **{older_importance*100:.1f}%** of total influence
                        
                        {"✅ The model focuses more on **recent patterns**, which is typical for short-term predictions." if recent_importance > older_importance else "⚠️ The model weighs **older patterns** heavily, suggesting it identifies longer-term trends."}
                        """)
                        
                        # Trend Analysis
                        st.write("**📈 Prediction Confidence Analysis**")
                        
                        # Calculate prediction volatility as confidence indicator
                        pred_volatility = np.std(predictions[-20:]) if len(predictions) > 20 else np.std(predictions)
                        price_volatility = np.std(y_test_actual[-20:]) if len(y_test_actual) > 20 else np.std(y_test_actual)
                        
                        confidence_score = max(0, min(100, 100 - (pred_volatility / price_volatility * 50)))
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Model Confidence", f"{confidence_score:.1f}%")
                            if confidence_score > 70:
                                st.success("High confidence - Model shows stable predictions")
                            elif confidence_score > 50:
                                st.warning("Moderate confidence - Some prediction uncertainty")
                            else:
                                st.error("Low confidence - High market volatility detected")
                        
                        with col2:
                            # Risk indicator
                            future_trend = "Upward 📈" if future_predictions[-1][0] > current_price else "Downward 📉"
                            trend_magnitude = abs(future_predictions[-1][0] - current_price) / current_price * 100
                            
                            st.metric("Predicted Trend", future_trend)
                            st.write(f"Magnitude: {trend_magnitude:.2f}%")
                        
                        st.success("""
                        ✅ **Explainability Analysis Complete!**
                        
                        **How to Interpret:**
                        - **Higher bars** = Those time periods had MORE impact on the prediction
                        - **⭐ Stars** = Top 3 most influential days
                        - **Colors** = Red (low impact) → Yellow (medium) → Green (high impact)
                        
                        This transparency helps you understand **WHY** the AI made its prediction, 
                        building trust in automated decision-making systems.
                        """)
                
        except Exception as e:
            st.error(f"Error: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
else:
    st.info("👈 Configure settings and click 'Load & Predict' to start")
    
    # Show example
    st.subheader("📚 How it works:")
    st.write("""
    1. **Enter a stock ticker** (e.g., AAPL for Apple, TSLA for Tesla)
    2. **Choose prediction horizon** (how many days ahead)
    3. **Click Load & Predict** to:
       - Fetch historical data
       - Train LSTM deep learning model
       - Generate future price predictions
       - Show feature importance explainability
    
    **Key Features:**
    - 📈 Real-time stock data from Yahoo Finance
    - 🤖 LSTM neural network for time series prediction
    - 🔍 Feature importance analysis for AI explainability
    - 📊 Interactive visualizations
    - 📉 Performance metrics (RMSE, MAPE, Accuracy)
    """)

# Footer
st.write("---")
st.caption("Built with Streamlit, TensorFlow, and Feature Analysis | Stock Prediction Dashboard with AI Explainability")