# =====================================================================
# ARMA-GARCH modelling of WTI crude oil futures (CL=F) log returns
# =====================================================================

# ---------------------------------------------------------------------
# 0. Environment setup
# ---------------------------------------------------------------------
rm(list = ls())   # clear memory
cat("\014")       # clear console
graphics.off()    # clear all open plots
plot.new()        # start with a blank plotting page

# ---------------------------------------------------------------------
# 1. Libraries
# ---------------------------------------------------------------------
library(quantmod)
library(tseries)
library(fUnitRoots)
library(forecast)
library(stats)
library(rugarch)
library(fGarch)
library(FinTS)
library(fBasics)
library(mice)

# ---------------------------------------------------------------------
# 2. Data: download WTI crude oil futures and build the returns series
# ---------------------------------------------------------------------
Start <- "1991-01-01"
End <- "2026-06-14"
# getSymbols("DCOILBRENTEU", src = "FRED", from = "2024-01-01", to = Today)
getSymbols("CL=F", src = "yahoo", from = Start , to = End)
df    <- `CL=F`


df$P <- df$`CL=F.Close`   # close price ($/barrel)
df$P[df$P < 0] <- NA      # treat negative-price spikes as missing

# ---- PMM imputation of P -------------------------------------------
# mice() requires >= 2 columns, so build a temporary data frame with the
# date index as a second variable.  Run a single PMM imputation, extract
# the completed Price column, then write it back into df$P.
tmp <- data.frame(date_idx = as.numeric(index(df)),
                  Price    = as.numeric(df$P))

mids_obj           <- mice(tmp, method = "pmm", m = 1, printFlag = FALSE)
tmp$Price_imputed  <- complete(mids_obj, 1)$Price

df$P <- tmp$Price_imputed   # imputed series replaces the original
df$p <- log(df$P)           # log price
df$r <- diff(df$p)          # log returns

P <- df$P
p <- na.omit(df$p)
r <- na.omit(df$r)

# ---------------------------------------------------------------------
# 3. Exploratory plots
# ---------------------------------------------------------------------
plot(P,   main = "Time series plot of oil", ylab = "$/barrel")
plot(p, main = "Log price")
plot(r, main = "Log returns")

# Serial correlation in level and returns
par(mfrow = c(1, 2))
acf(p,  main = "ACF: log price")
acf(r,  main = "ACF: returns")

# Partial autocorrelation
pacf(p, main = "PACF: log price")
pacf(r, main = "PACF: returns")

# ARCH effects (volatility clustering shows up in squared series)
acf(p^2, main = "ACF: log price squared")
acf(r^2, main = "ACF: returns squared")

par(mfrow = c(1, 1))

# ---------------------------------------------------------------------
# 4. GARCH(1,1) -- Gaussian innovations (fGarch)
# ---------------------------------------------------------------------
m1 <- garchFit(~ garch(1, 1), data = r, trace = FALSE, include.mean = FALSE)
summary(m1)

# Standardised-residual moment tests
m1_res    <- m1@residuals
m1_vol    <- m1@sigma.t
m1_st_res <- m1_res / m1_vol
n         <- length(m1_st_res)

skew_t <- skewness(m1_st_res) / sqrt(6  / n)    # H0: symmetric
kurt_t <- kurtosis(m1_st_res) / sqrt(24 / n)    # H0: mesokurtic
print(skew_t)
print(kurt_t)

#ERRORS ARE SKEWED AND LEPTOKURTIC THEREFORE WE WILL USE A SKEWED T DISTRIUBTION

# ---------------------------------------------------------------------
# 5. GARCH(1,1) -- skewed Student-t innovations (fGarch)
# ---------------------------------------------------------------------
m2 <- garchFit(~ garch(1, 1), data = r, trace = FALSE,
               include.mean = FALSE, cond.dist = "sstd")
summary(m2)
m2@fit$coef

# Test whether the skew parameter differs from 1 (i.e. asymmetric)
skew_par_t <- (m2@fit$coef[4] - 1) / m2@fit$se.coef[4]
print(skew_par_t)
#SKEWED PARAMETER DIFFERS SIGNIFICANTLY FROM 1
# ---------------------------------------------------------------------
# 6. rugarch model fits (used in the cross-model comparison)
# ---------------------------------------------------------------------
# Helper: Engle-Ng sign bias test on the standardised residuals of a
# rugarch fit.  Returns ONLY the coefficient significance table.
sign_bias_table <- function(fit) {
  res    <- fit@fit$residuals
  sigma  <- fit@fit$sigma
  st_res <- res / sigma
  n      <- length(st_res)

  x1 <- (res[1:(n - 1)] < 0) * 1            # indicator: previous return negative
  x2 <- x1 * res[1:(n - 1)]                 # negative size bias regressor
  x3 <- (1 - x1) * res[1:(n - 1)]           # positive size bias regressor
  y  <- st_res[2:n]

  lm_fit <- lm(y^2 ~ x1 + x2 + x3)
  summary(lm_fit)$coefficients              # significance tests only
}

# --- m3: sGARCH(1,1) -- sstd ----------------------------------------
m3_ug_spec <- ugarchspec(
  variance.model     = list(model = "sGARCH",   garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(0, 0), include.mean = FALSE),
  distribution.model = "sstd")
m3_ug <- ugarchfit(m3_ug_spec, r)
m3_ug

plot(m3_ug, which = 8)
plot(m3_ug, which = 9)

sign_bias_table(m3_ug)

# --- m4: gjrGARCH(1,1) -- sstd --------------------------------------
# sGARCH above fails to capture the classic leverage effect; gjrGARCH adds it.
m4_ug_spec <- ugarchspec(
  variance.model     = list(model = "gjrGARCH", garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(0, 0), include.mean = FALSE),
  distribution.model = "sstd")
m4_ug <- ugarchfit(m4_ug_spec, r)
m4_ug

sign_bias_table(m4_ug)

# --- m5: eGARCH(1,1) -- std -----------------------------------------
# eGARCH improves on leverage capture but inverse-leverage borderline (~0.05).
m5_ug_spec <- ugarchspec(
  variance.model     = list(model = "eGARCH",   garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(0, 0), include.mean = FALSE),
  distribution.model = "std")
m5_ug <- ugarchfit(m5_ug_spec, r)
m5_ug

sign_bias_table(m5_ug)

# --- m6: iGARCH(1,1) -- sstd ----------------------------------------
# iGARCH better on inverse-leverage but classic leverage borderline (~0.02).
m6_ug_spec <- ugarchspec(
  variance.model     = list(model = "iGARCH",   garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(0, 0), include.mean = FALSE),
  distribution.model = "sstd")
m6_ug <- ugarchfit(m6_ug_spec, r)
m6_ug



# --- m6.2: GARCH-M(1,1) -- sstd (alternate specification) -----------
m6.2_ug_spec <- ugarchspec(
  variance.model     = list(model = "sGARCH", garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(0, 0), include.mean = TRUE
                            ,archm = TRUE,
                            archpow = 2
                            ),
  distribution.model = "sstd")
m6.2_ug <- ugarchfit(m6.2_ug_spec, r)
m6.2_ug

sign_bias_table(m3_ug)
sign_bias_table(m4_ug)
sign_bias_table(m5_ug)
sign_bias_table(m6_ug)
sign_bias_table(m6.2_ug)

# ---- Bar plot: sign-bias p-values for x1, x2, x3 across models ------
# Rows of the matrix are regressors (x1 = sign bias, x2 = negative-size,
# x3 = positive-size); columns are the five GARCH models.  We transpose
# so each x-axis group is a regressor and bars within a group are coloured
# by model.
sb_models <- list(sGARCH     = m3_ug,
                  gjrGARCH   = m4_ug,
                  eGARCH     = m5_ug,
                  iGARCH     = m6_ug,
                  mGARCH = m6.2_ug)

sb_pvals <- sapply(sb_models, function(fit) {
  sign_bias_table(fit)[c("x1", "x2", "x3"), "Pr(>|t|)"]
})                                  # 3 x 5 (rows: x1,x2,x3 | cols: models)

sb_cols <- c("steelblue", "tomato", "seagreen", "goldenrod", "purple")

par(mfrow = c(1, 1), mar = c(5, 4, 4, 2) + 0.1)
bp <- barplot(t(sb_pvals), beside = TRUE, col = sb_cols,
              ylim = c(0, max(c(sb_pvals, 0.06)) * 1.20),
              main = "Sign-bias test p-values by model",
              ylab = "p-value",
              names.arg = c("Classic leverage (x1)",
                            "Unproportional CL (x2)",
                            "Inverse Leverage (x3)"),
              legend.text = colnames(sb_pvals),
              args.legend = list(x = "topright", bty = "n", cex = 0.8))
abline(h = 0.05, lty = 2, col = "red")   # 5% significance threshold

# ---------------------------------------------------------------------
# 7. Cross-model information criteria (AIC and BIC only)
#    Rows:    AIC, BIC
#    Columns: each GARCH model
# ---------------------------------------------------------------------
ic_models <- list(sGARCH     = m3_ug,
                  gjrGARCH   = m4_ug,
                  eGARCH     = m5_ug,
                  iGARCH     = m6_ug,
                  gjrGARCH_2 = m6.2_ug)

ic_table <- sapply(ic_models, function(fit) {
  ic <- infocriteria(fit)
  c(AIC = ic["Akaike", 1],
    BIC = ic["Bayes",  1])
})
ic_table <- as.data.frame(round(ic_table, 4))
print(ic_table)

#EGARCH IS SMALLEST IN AIC AND BIC

# Quick look at eGARCH standardised residuals
par(mfrow=c(1,1))
plot(m5_ug@fit$residuals / m5_ug@fit$sigma, type = "l",
     main = "eGARCH standardised residuals")

# ---------------------------------------------------------------------
# 8. ARMA modelling of the log-price level
# ---------------------------------------------------------------------
# auto.arima on the log price (lambda = 1 => no further transform)
m7 <- auto.arima(df$p, lambda = 1)

# Hand-picked ARIMA(2,1,0) for comparison
m8 <- arima(p, order = c(2, 1, 0), include.mean = FALSE, method = "ML")

# ---- 8.1 BIC search over ARIMA(p, 1, 0) -----------------------------
max_p   <- 10
n_p     <- length(p)
bic_vec <- rep(NA, max_p)

for (i in 1:max_p) {
  tryCatch({
    fit_i      <- arima(p, order = c(i, 1, 0),
                        include.mean = FALSE, method = "ML")
    bic_vec[i] <- AIC(fit_i, k = log(n_p))   # AIC(k = log n) == BIC
  }, error = function(e) NULL)               # skip non-convergent orders
}

bic_table <- data.frame(AR_order = 1:max_p, BIC = round(bic_vec, 4))
print(bic_table)

par_best <- which.min(bic_vec)
cat("Best AR order by BIC: p =", par_best, "\n")

# ---- 8.2 Fit best AR; refit with selected lags constrained ----------
m9 <- arima(p, order = c(par_best, 1, 0),
            include.mean = FALSE, method = "ML")

# t-statistics for each AR lag
se_phi <- sqrt(diag(m9$var.coef))
t      <- m9$coef / se_phi
round(t, 3)

# Build the `fixed` vector for the refit (matches original logic).
t      <- unname(as.numeric(t))
t_omit <- numeric(par_best)
for (i in 1:par_best) {
  if (abs(t[i]) < 1.96) {
    t_omit[i] <- 0
  } else {
    t_omit[i] <- t[i]
  }
}
ind          <- which(t_omit == 0)
omitphi      <- rep(NA, par_best)
omitphi[ind] <- 0

m9.2 <- arima(p, order = c(par_best, 1, 0), fixed = omitphi)

# ---- 8.3 BIC search over ARIMA(0, 1, q) -----------------------------
max_q     <- 10
bic_vec_q <- rep(NA, max_q)

for (j in 1:max_q) {
  tryCatch({
    fit_j        <- arima(p, order = c(0, 1, j),
                          include.mean = FALSE, method = "ML")
    bic_vec_q[j] <- AIC(fit_j, k = log(n_p))
  }, error = function(e) NULL)
}

bic_table_q <- data.frame(MA_order = 1:max_q, BIC = round(bic_vec_q, 4))
print(bic_table_q)

qar_best <- which.min(bic_vec_q)
cat("Best MA order by BIC: q =", qar_best, "\n")

# ---- 8.4 Fit best MA; refit with selected lags constrained ----------
m10 <- arima(p, order = c(0, 1, qar_best),
             include.mean = FALSE, method = "ML")

se_theta <- sqrt(diag(m10$var.coef))
t_ma     <- m10$coef / se_theta
round(t_ma, 3)

t_ma      <- unname(as.numeric(t_ma))
t_omit_ma <- numeric(qar_best)
for (j in 1:qar_best) {
  if (abs(t_ma[j]) < 1.96) {
    t_omit_ma[j] <- 0
  } else {
    t_omit_ma[j] <- t_ma[j]
  }
}
ind_ma            <- which(t_omit_ma == 0)
omittheta         <- rep(NA, qar_best)
omittheta[ind_ma] <- 0

m10.2 <- arima(p, order = c(0, 1, qar_best), fixed = omittheta)

# ---------------------------------------------------------------------
# 9. Residual diagnostics for the ARIMA fits
# ---------------------------------------------------------------------
m7_res    <- na.omit(as.numeric(m7$residuals))
m8_res    <- na.omit(as.numeric(m8$residuals))
m9.2_res  <- na.omit(as.numeric(m9.2$residuals))
m10.2_res <- na.omit(as.numeric(m10.2$residuals))


m7sigma = sqrt(m7$sigma2)
m8sigma = sqrt(m8$sigma2)
m9.2sigma = sqrt(m9.2$sigma2)
m10.2sigma = sqrt(m10.2$sigma2)

# Residual ACFs
par(mfrow=c(1,2))
acf(m7_res,    main = "Residual ACF: auto.arima")
acf(m8_res,    main = "Residual ACF: ARIMA(2,1,0)")
acf(m9.2_res,  main = "Residual ACF: best AR (constrained)")
acf(m10.2_res, main = "Residual ACF: best MA (constrained)")
#ALL CAPTURE SERIAL CORRELATION WELL
par(mfrow=c(1,1))
# Forecast for the hand-picked ARIMA(2,1,0)
# autoplot(forecast(m7, h = 20), include = 60)
#autoplot(forecast(m8, h = 20), include = 60)

# Ljung-Box tests for residual autocorrelation
lag_lb <- round(log(n))
#Box.test(m7_res/m7sigma,    lag = lag_lb, type = "Ljung")
#Box.test(m8_res/m8sigma,    lag = lag_lb, type = "Ljung")
#Box.test(m9.2_res/m9.2sigma,  lag = lag_lb, type = "Ljung")
#Box.test(m10.2_res/m10.2sigma, lag = lag_lb, type = "Ljung")

# Ljung-Box tests for residual ARCH Effects
#Box.test((m7_res^2)/m7$sigma2,    lag = lag_lb, type = "Ljung")
#Box.test((m8_res^2)/m8$sigma2,    lag = lag_lb, type = "Ljung")
#Box.test((m9.2_res^2)/m9.2$sigma2,  lag = lag_lb, type = "Ljung")
#Box.test((m10.2_res^2)/m10.2$sigma2, lag = lag_lb, type = "Ljung")

#P-VALUES READ FAR BELOW 5%
# ---------------------------------------------------------------------
# 10. Combined ARMA(2,0)-eGARCH(1,1) with sstd innovations
# ---------------------------------------------------------------------
m11_ug_spec <- ugarchspec(
  variance.model     = list(model = "eGARCH",   garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(2, 0), include.mean = FALSE),
  distribution.model = "sstd")
m11_ug <- ugarchfit(m11_ug_spec, r)
m11_ug
m11_ug@fit$coef

m12_ug_spec <- ugarchspec(
  variance.model     = list(model = "eGARCH",   garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(4, 0), include.mean = FALSE),
  distribution.model = "sstd")
m12_ug <- ugarchfit(m12_ug_spec, r)
m12_ug
m12_ug@fit$coef

m13_ug_spec <- ugarchspec(
  variance.model     = list(model = "eGARCH",   garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(0, 4), include.mean = FALSE),
  distribution.model = "sstd")
m13_ug <- ugarchfit(m13_ug_spec, r)
m13_ug
m13_ug@fit$coef

sign_bias_table(m11_ug)
sign_bias_table(m12_ug)
sign_bias_table(m13_ug)

z11 = m11_ug@fit$residuals / m11_ug@fit$sigma
z12 = m12_ug@fit$residuals / m12_ug@fit$sigma
z13 = m13_ug@fit$residuals / m13_ug@fit$sigma

Box.test((z11),lag = lag_lb, type = "Ljung")
Box.test((z12),lag = lag_lb, type = "Ljung")
Box.test((z13),lag = lag_lb, type = "Ljung")

Box.test((z11)^2,lag = lag_lb, type = "Ljung")
Box.test((z12)^2,lag = lag_lb, type = "Ljung")
Box.test((z13)^2,lag = lag_lb, type = "Ljung")


#MA(4)-EGARCH(1,1) Gives the highest p vlaues

ic_models <- list(AR2     = m11_ug,
                  AR4   = m12_ug,
                  MA4     = m13_ug)

ic_table <- sapply(ic_models, function(fit) {
  ic <- infocriteria(fit)
  c(AIC = ic["Akaike", 1],
    BIC = ic["Bayes",  1])
})

ic_table <- as.data.frame(round(ic_table, 4))
print(ic_table)

#MIN AIC IS AR(4) MIN BIC IS AR(2)



#THEREFORE ALL SIGN BIAS TESTS FOR AR2 ARE CAPTURED CORRECTLY AND BIC IS MINIMISED WHICH 
#ALLOWS FOR EASIER INTERPRETATBILITY
#AR2-EGARCH IS OPTIMAL FOR TIME HORIZONS POST COVID 19 I.E. 2022 UNTIL TODAY FOR FORECASTING
#AR4 MAY BE FITTED INSTEAD, BUT IT RUNS THE TRADEOFF OF BEING MORE COMPLICATED AND LESS INTERPRETABLE
