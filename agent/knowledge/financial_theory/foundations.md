## Financial Theory Foundations

### Efficient Market Hypothesis (EMH)

**Three Forms**:
1. **Weak form**: Prices reflect all historical market data
2. **Semi-strong form**: Prices reflect all public information  
3. **Strong form**: Prices reflect all information, public and private

**Behavioral Critiques**:
- Loss aversion, overconfidence, herding, anchoring, recency bias

**Implications for ML Trading**:
- ML must find transient inefficiencies
- Alpha decays as strategies become crowded
- Focus on speed, alternative data, or behavioral patterns

---

### Modern Portfolio Theory (MPT)

**Markowitz Mean-Variance Optimization**:
```python
minimize: w^T Σ w
subject to: w^T μ = target_return, sum(w) = 1
```

**Limitations**:
- Assumes normal distribution (fat tails in crypto)
- Requires estimating expected returns (notoriously difficult)
- Sensitive to input errors

---

### Risk Parity

**Core Idea**: Allocate by risk contribution, not capital.

```python
risk_contribution_i = w_i * (Σ w)_i / sqrt(w^T Σ w)
# Target: equal risk contribution from each asset
```

---

### Kelly Criterion

**Optimal Position Sizing**:
```
f* = (p * b - q) / b
```
Where p = win probability, q = loss probability, b = net odds

**Continuous Version** (for trading):
```
f* = μ / σ²
```

**Fractional Kelly**: Use half-Kelly or quarter-Kelly to reduce volatility.

---

### Market Microstructure

**Liquidity Measures**:
- Bid-ask spread: `(ask - bid) / mid_price`
- Market depth: Volume at best prices
- Price impact: Slippage per unit volume

**Slippage Models**:
```
slippage_pct = α * sqrt(order_size / daily_volume)
```
Crypto majors α: 0.2 - 0.5

---

### Derivatives Pricing

**Perpetual Swap Funding**:
```
funding_rate = interest_rate + premium_index
premium_index = clamp((mark_price - index_price) / index_price, -0.05, 0.05) / 8
```

**Basis Trading**:
- Basis = Futures_Price - Spot_Price
- Cash-and-carry: long spot, short futures when basis > funding cost

---

### Time Series Analysis

**Stationarity Tests**:
- ADF: H0 = unit root (non-stationary)
- KPSS: H0 = stationary
- Hurst Exponent: H < 0.5 mean-reverting, H > 0.5 trending

**Cointegration**: Two non-stationary series may have stationary linear combination.
Application: Pairs trading, statistical arbitrage

---

### Risk Management

**Value at Risk (VaR)**:
```
VaR_95 = portfolio_value * 1.645 * σ * √horizon
```

**Conditional VaR (CVaR)**: Expected loss given loss exceeds VaR.

**Position Sizing Rules**:
1. Fixed fractional: Risk X% of capital
2. Volatility targeting: Maintain constant vol
3. Kelly-based: Size proportional to edge/variance

---

### Practical Implications for ML

1. **Feature Engineering**: Use theory-guided features (funding z-scores, basis term structure)
2. **Label Design**: Triple-barrier method, volatility-adjusted returns
3. **Validation**: Walk-forward testing, test across regimes
4. **Deployment**: Monitor for concept drift, circuit breakers
