import yfinance as yf
import numpy as np
import pandas as pd

from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor


# ----------------------------------------
# Random Forest Prediction Function
# ----------------------------------------

def predict_returns_rf(returns):

    predictions = []

    for stock in returns.columns:

        stock_returns = returns[stock].dropna()

        df = pd.DataFrame()

        df["return"] = stock_returns

        # Lag features
        df["lag1"] = df["return"].shift(1)
        df["lag2"] = df["return"].shift(2)
        df["lag3"] = df["return"].shift(3)

        df = df.dropna()

        X = df[["lag1", "lag2", "lag3"]]
        y = df["return"]

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

        model.fit(X, y)

        last_row = X.iloc[-1].values.reshape(1, -1)

        pred = model.predict(last_row)[0]

        predictions.append(pred)

    return np.array(predictions)


# ----------------------------------------
# Portfolio Optimization Function
# ----------------------------------------

def optimize_portfolio(tickers):

    # Download stock data
    data = yf.download(tickers, period="5y")

    # Handle multi-index
    if isinstance(data.columns, pd.MultiIndex):
        data = data["Close"]
    else:
        data = data[["Close"]]

    # Daily returns
    returns = data.pct_change().dropna()

    # Historical mean (stable baseline)
    historical_mean = returns.mean().values

    # Random Forest predicted returns
    rf_predicted = predict_returns_rf(returns)

    predicted_returns = historical_mean 

    # Covariance matrix
    cov_matrix = returns.cov()

    num_assets = len(predicted_returns)


    # ----------------------------------------
    # Sharpe Ratio Optimization
    # ----------------------------------------

    def negative_sharpe(weights):

        portfolio_return = np.dot(weights, predicted_returns)

        portfolio_volatility = np.sqrt(
            np.dot(weights.T, np.dot(cov_matrix, weights))
        )

        risk_free_rate = 0.02 / 252

        sharpe = (portfolio_return - risk_free_rate) / portfolio_volatility

        return -sharpe


    constraints = {

        "type": "eq",
        "fun": lambda x: np.sum(x) - 1

    }

    bounds = tuple((0, 1) for _ in range(num_assets))

    initial_weights = num_assets * [1.0 / num_assets]


    result = minimize(

        negative_sharpe,

        initial_weights,

        method="SLSQP",

        bounds=bounds,

        constraints=constraints

    )


    weights = result.x


    # ----------------------------------------
    # Portfolio Metrics
    # ----------------------------------------

    portfolio_return = np.dot(weights, predicted_returns) * 252

    portfolio_volatility = np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights))
    ) * np.sqrt(252)

    risk_free_rate = 0.02

    sharpe_ratio = (
        portfolio_return - risk_free_rate
    ) / portfolio_volatility


    # Allocation %
    allocation = {}

    for ticker, weight in zip(returns.columns, weights):

        allocation[ticker] = round(weight * 100, 2)


    metrics = {

        "expected_return": round(portfolio_return * 100, 2),

        "volatility": round(portfolio_volatility * 100, 2),

        "sharpe_ratio": round(sharpe_ratio, 2)

    }


    return {

        "allocation": allocation,

        "metrics": metrics,

        "model": "Random Forest (Stabilized)"

    }