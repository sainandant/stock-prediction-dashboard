# 📈 Stock Price Prediction Dashboard with AI Explainability

An intelligent stock prediction system using LSTM deep learning with feature importance analysis for transparent AI decision-making.

## 🌟 Features

- **Real-Time Data**: Fetches live stock data from Yahoo Finance
- **LSTM Predictions**: Deep learning model for accurate time series forecasting
- **AI Explainability**: Feature importance analysis showing which time periods influenced predictions
- **Interactive Visualizations**: Dynamic charts with Plotly
- **Performance Metrics**: RMSE, MAPE, and accuracy scores
- **Confidence Analysis**: Model confidence and trend prediction

## 🛠️ Tech Stack

- **Python 3.8+**
- **Streamlit** - Interactive web interface
- **TensorFlow/Keras** - LSTM neural network
- **yfinance** - Stock market data
- **Plotly** - Interactive visualizations
- **scikit-learn** - Data preprocessing
- **NumPy & Pandas** - Data manipulation

## 📦 Installation
```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install streamlit pandas numpy matplotlib plotly yfinance scikit-learn tensorflow
```

## 🚀 Usage
```bash
python -m streamlit run app.py
```

Open browser at `http://localhost:8501`

## 💡 How It Works

1. **Data Collection**: Downloads historical stock data (2 years)
2. **Data Preprocessing**: Normalizes prices using MinMaxScaler
3. **Sequence Creation**: Creates time-series sequences for LSTM input
4. **Model Training**: Trains LSTM with 2 layers, dropout regularization
5. **Prediction**: Forecasts future prices for specified days
6. **Explainability**: Analyzes feature importance through perturbation analysis

## 📊 Model Architecture
```
LSTM(50 units, return_sequences=True)
→ Dropout(0.2)
→ LSTM(50 units)
→ Dropout(0.2)
→ Dense(25)
→ Dense(1)
```

## 🎯 Use Cases for Deriv

- **Trading Strategy Development**: Predictive analytics for automated trading
- **Risk Management**: Confidence scoring for position sizing
- **Market Analysis**: Understanding price patterns and trends
- **Client Tools**: Transparent AI predictions for traders
- **Model Explainability**: Meeting regulatory requirements for AI transparency

## 📈 Key Metrics

- **RMSE**: Root Mean Square Error - measures prediction accuracy
- **MAPE**: Mean Absolute Percentage Error - error as percentage
- **Accuracy**: 100 - MAPE
- **Feature Importance**: Shows which past days influenced predictions most

## 🔮 Features Demonstrated

✅ **Advanced Modeling** - LSTM deep learning for time series
✅ **Explainability** - Feature importance analysis (alternative to SHAP)
✅ **Predictive Analytics** - Multi-day forecasting
✅ **Data Visualization** - Interactive Plotly charts
✅ **Performance Monitoring** - Real-time accuracy metrics

## 🌐 Future Enhancements

- [ ] Multiple stock comparison
- [ ] Technical indicators (RSI, MACD, Bollinger Bands)
- [ ] News sentiment integration
- [ ] Portfolio optimization
- [ ] Real-time alerts
- [ ] Model ensemble (LSTM + Transformer)
- [ ] Deployment to cloud

## 📝 Sample Usage

Try these tickers:
- **AAPL** - Apple Inc.
- **TSLA** - Tesla
- **GOOGL** - Google
- **MSFT** - Microsoft
- **AMZN** - Amazon

## 🤝 About

Built as part of AI Engineer application portfolio for Deriv, demonstrating:
- Deep learning expertise
- AI explainability implementation
- Production-ready ML systems
- Financial technology applications

## 📄 License

MIT License - Free to use and modify

---

**Built with ❤️ using Streamlit, TensorFlow, and Feature Analysis**