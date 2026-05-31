## Crypto Market Microstructure Primer

### Key Characteristics

- **24/7 trading** → no "overnight gap" but continuous regime shifts
- **Exchange fragmentation** → price discrepancies, arbitrage opportunities
- **Perpetual swaps**: funding rate mechanism creates mean-reversion pressure
- **Liquidation cascades**: leveraged positions amplify downside moves

### Order Flow Dynamics

1. **Maker-Taker Model**: Most exchanges use maker-taker fee structure
   - Makers provide liquidity (limit orders), receive rebates
   - Takers remove liquidity (market orders), pay fees
   - Fee tiers based on 30-day volume

2. **Order Book Depth**: 
   - Top of book (best bid/ask) most liquid
   - Depth decreases exponentially away from mid-price
   - Crypto books typically thinner than traditional markets

3. **Slippage Models**:
   - Linear approximation: `slippage = order_size / daily_volume * price_impact_coefficient`
   - Square-root model: `slippage ∝ sqrt(order_size)`
   - Empirical calibration needed per exchange/pair

### Funding Rate Mechanics

Perpetual swaps use funding to anchor spot:

```
funding_rate = interest_rate_component + premium_component
premium_component = clamp((mark_price - index_price) / index_price, -0.05, 0.05) / 8
```

- Positive funding: longs pay shorts (perp trading at premium)
- Negative funding: shorts pay longs (perp trading at discount)
- Paid every 8 hours on most exchanges

### Liquidation Dynamics

1. **Maintenance Margin**: Position liquidated when equity < maintenance_margin
2. **Liquidation Price**: 
   ```
   long_liq_price = entry_price * (1 - initial_margin + maintenance_margin)
   short_liq_price = entry_price * (1 + initial_margin - maintenance_margin)
   ```
3. **Cascade Risk**: Large liquidations → price impact → more liquidations

### Data Quality Issues

- **Missing candles**: API outages, exchange downtime
- **Wash trading**: Artificial volume on smaller exchanges
- **Timestamp issues**: Clock skew, different timezone conventions
- **Survivorship bias**: Delisted coins disappear from historical data

### Practical Implications for ML

1. **Feature Engineering**:
   - Use funding rate z-scores, not raw values
   - Normalize orderbook imbalance by recent volume
   - Account for time-of-day effects (Asian/European/US sessions)

2. **Labeling**:
   - Forward returns must account for funding costs
   - Consider triple-barrier labeling for entry/exit
   - Use volatility-adjusted returns for comparability

3. **Backtesting**:
   - Include realistic slippage models
   - Account for partial fills in limit order strategies
   - Test across multiple exchanges for robustness
