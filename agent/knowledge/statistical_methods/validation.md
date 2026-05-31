## Statistical Rigor for ML Trading Models

### Walk-Forward Validation

Standard k-fold CV leaks information in time series. Use walk-forward instead:

```python
def walk_forward_split(data, train_windows, test_window):
    """Generate expanding window splits."""
    for i in range(len(train_windows)):
        train_end = train_windows[i]
        test_start = train_end
        test_end = test_start + test_window
        yield data[:train_end], data[train_end:test_end]
```

**Key considerations**:
- Minimum 3-5 out-of-sample periods for statistical significance
- Expanding vs rolling window trade-off
- Gap between train/test to avoid lookahead

### Purged Cross-Validation

For labeled data with overlapping windows, use purged CV:

1. **Purge**: Remove training samples that overlap with test period
2. **Embargo**: Additional buffer to prevent leakage through autocorrelation

```python
def purged_kfold(n_samples, test_size, embargo_size):
    """Generate purged k-fold indices."""
    # Implementation ensures no temporal leakage
    pass
```

### Deflated Sharpe Ratio

Account for multiple testing when evaluating strategies:

```
DSR = Sharpe * sqrt(1 - (1 - gamma) * M / N)
```

Where:
- `gamma` = Euler-Mascheroni constant (~0.577)
- `M` = number of trials
- `N` = number of observations

**Interpretation**: A Sharpe of 2.0 from 100 trials is less significant than from 5 trials.

### Multiple Testing Correction

When testing many hypotheses:

1. **Bonferroni**: `alpha_corrected = alpha / num_tests`
   - Conservative, controls family-wise error rate
   
2. **Benjamini-Hochberg**: Controls false discovery rate
   - More powerful for exploratory research
   
3. **Deflated Sharpe**: Specifically for strategy evaluation

### Survival Bias Awareness

Common sources of survival bias:

- **Delisted coins**: Only analyze coins that exist today
- **Exchange closures**: FTX, Mt. Gox, etc. disappeared
- **Token renames/mergers**: Historical data discontinuities

**Mitigation**:
- Use point-in-time universes
- Include delisted assets in backtests
- Document data source and timestamp

### Concept Drift Detection

Markets evolve. Monitor for drift:

1. **Feature distribution shift**:
   - Kolmogorov-Smirnov test on feature distributions
   - Population Stability Index (PSI)
   
2. **Concept shift** (relationship changes):
   - Rolling model performance
   - CUSUM charts on residuals

3. **Regime detection**:
   - Hidden Markov Models
   - Change point detection algorithms

### Stationarity Considerations

Most ML models assume i.i.d. data. Financial time series are not:

**Tests**:
- **ADF (Augmented Dickey-Fuller)**: Tests for unit root
- **KPSS**: Tests for stationarity around trend
- **Hurst Exponent**: Measures long-term memory

**Transformations**:
- Differencing: `return_t = log(price_t) - log(price_{t-1})`
- Detrending: Remove linear/polynomial trend
- Normalization: Rolling z-score

### Information Criteria

For model selection beyond cross-validation:

- **AIC**: `2k - 2ln(L)` where k=params, L=likelihood
- **BIC**: `k*ln(n) - 2ln(L)` - penalizes complexity more
- **AICc**: AIC with small-sample correction

**Use case**: Compare non-nested models, penalize overfitting

### Confidence Intervals

Never report point estimates alone:

1. **Bootstrap CI**: Resample returns, recalculate metric
2. **Block Bootstrap**: Preserve autocorrelation structure
3. **Bayesian CI**: Posterior distribution of parameters

**Example**:
```
Sharpe = 1.5 [95% CI: 0.8 - 2.3]
```

### Power Analysis

Before running experiments, ensure adequate sample size:

```python
from statsmodels.stats.power import TTestIndPower

# How many observations needed to detect Sharpe difference?
effect_size = 0.5  # Cohen's d
power = 0.8
alpha = 0.05
n_needed = TTestIndPower().solve_power(effect_size=effect_size, power=power, alpha=alpha)
```

### Reporting Standards

Always report:

1. **In-sample vs out-of-sample** performance separately
2. **Transaction costs**: fees, slippage, spread
3. **Capacity**: AUM limits before alpha decays
4. **Turnover**: Average holding period, trades per day
5. **Drawdown statistics**: max, average, recovery time
6. **Correlation** to benchmark (BTC, ETH, etc.)
