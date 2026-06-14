# Quant-Minidesk
Pipeline: model log prices with ARIMA(2,1,0), then model residuals with eGARCH for conditional volatility. Rolling-window forecasting re-estimates both models each step. Bootstrap-based standard errors (optionally in C++), with results exported for analysis in Python/R: forecast accuracy, residual diagnostics, volatility persistence.
