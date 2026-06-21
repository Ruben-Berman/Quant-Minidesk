# Quant-Minidesk

A compact quant study of WTI crude oil that pairs a rigorous R model-selection
workflow with a Python rolling-window forecast animation. The chosen
specification is an ARIMA(2,1,0) mean model on log prices combined with an
EGARCH(1,1) model with skewed Student-t innovations for conditional
volatility.

![WTI rolling forecast snapshot](Snapshot.png)

## Rolling Forecast Animation

The four-panel rolling forecast, focused on the four highlighted crisis windows (Gulf War, Global Financial Crisis, COVID crash, and the 2022 energy shock):

https://github.com/user-attachments/assets/d48842fe-fe2d-4b43-bf14-727522b28429


## Overview

The project has two complementary parts:

- **`Project_ARMA_GARCH.R`** - the research and model-selection study. It downloads WTI futures, builds the log-return series, and systematically compares candidate volatility and mean specifications using formal diagnostics and information criteria.
- **`WTI_Event_Animation.py`** - the visualization. It runs the selected ARIMA(2,1,0)-EGARCH(1,1) model as a rolling, re-estimated forecast across the full 1990-to-today history and renders the results as a four-panel animation anchored to four major oil-market crises.
 
  - ## The R model-selection study
 
  - `Project_ARMA_GARCH.R` works through the following steps:
 
  - 1. **Data.** Downloads WTI crude oil futures (CL=F) from Yahoo Finance via quantmod, treats negative-price spikes as missing, and imputes the price series with predictive mean matching (mice). It then forms the log price and log-return series.
    2. 2. **Exploratory analysis.** ACF/PACF of the level and returns, plus squared series to reveal ARCH effects (volatility clustering).
       3. 3. **Innovation distribution.** Fits a GARCH(1,1) with Gaussian innovations, tests the standardized residuals for skewness and excess kurtosis, and on that basis moves to a skewed Student-t distribution.
          4. 4. **Volatility model comparison.** Estimates sGARCH, gjrGARCH, EGARCH, iGARCH, and GARCH-M specifications with rugarch, evaluates each with the Engle-Ng sign-bias tests (classic leverage, negative-size, positive-size), and compares them on AIC and BIC.
             5. 5. **Mean model selection.** Searches ARIMA(p,1,0) and ARIMA(0,1,q) orders by BIC, refits with insignificant lags constrained to zero, and checks residual ACFs and Ljung-Box statistics.
                6. 6. **Combined model.** Fits the combined ARMA-EGARCH(1,1) specifications and selects the final model.
                  
                   7. Conclusion: AR(2)-EGARCH(1,1) with skewed Student-t innovations is the preferred specification. It passes the sign-bias diagnostics, minimizes BIC, and remains the most interpretable choice for forecasting over the post-2022 period. AR(4) fits marginally better on AIC but trades interpretability for complexity.
                  
                   8. ## The Python rolling-forecast animation
                  
                   9. `WTI_Event_Animation.py` produces an event-anchored animation of a rolling ARIMA(2,1,0)-EGARCH(1,1) forecast over EIA WTI spot prices. At each origin it re-estimates both models on a 500-day window and runs a Monte Carlo forecast. The output has four panels:
                  
                   10. 1. **Price and forecast fan** with a Monte Carlo forecast distribution, plus VaR 5% and Expected Shortfall curves that appear automatically whenever the volatility half-life exceeds a trigger threshold.
                       2. 2. **AR(2) CSS loss surface** computed on the window's log returns.
                          3. 3. **EGARCH(1,1) conditional volatility.**
                             4. 4. **Persistence trace** across the full timeline, with the four event windows shaded.
                               
                                5. Origins step densely inside the four event windows (Gulf War, Global Financial Crisis, COVID crash, 2022 energy shock) and sparsely elsewhere, so crises play out slowly while calm periods pass quickly. The fitting routine uses warm-started estimates and escalating fallbacks so that boundary or non-convergent windows are rejected and refit.
                               
                                6. ## Repository contents
                               
                                7. | File | Description |
                                8. | --- | --- |
                                9. | `Project_ARMA_GARCH.R` | R model-selection study and diagnostics |
                                10. | `WTI_Event_Animation.py` | Python rolling-forecast animation |
                                11. | `wti_spot_cache.csv` | Cached EIA WTI spot price series |
                                12. | `Snapshot.png` | Still frame from the animation |
                                13. | `LICENSE` | MIT license |
                               
                                14. ## Requirements
                               
                                15. **Python**
                               
                                16. ```
                                    pip install numpy pandas matplotlib statsmodels arch xlrd imageio-ffmpeg
                                    ```

                                    **R**

                                    ```r
                                    install.packages(c(
                                      "quantmod", "tseries", "fUnitRoots", "forecast", "rugarch",
                                      "fGarch", "FinTS", "fBasics", "mice"
                                    ))
                                    ```

                                    ## Usage

                                    Run the model-selection study in R:

                                    ```r
                                    source("Project_ARMA_GARCH.R")
                                    ```

                                    Generate the animation in Python:

                                    ```bash
                                    python WTI_Event_Animation.py
                                    ```

                                    The animation reads `wti_spot_cache.csv` if present; delete it to refetch the latest spot series from the EIA.

                                    ## Notes

                                    - The R script downloads live data from Yahoo Finance, so exact figures may vary with the download date and any vendor revisions.
                                    - - The cached CSV keeps the Python animation reproducible without a network connection.
                                     
                                      - ## License
                                     
                                      - Released under the MIT License. See `LICENSE` for details.
