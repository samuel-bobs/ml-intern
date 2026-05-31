## Time Series Architectures for Financial ML

### TCN (Temporal Convolutional Network)

**Key Features**:
- Causal convolutions prevent lookahead
- Dilated convolutions capture long-range dependencies
- Residual connections for gradient flow

```python
class TCN(nn.Module):
    def __init__(self, input_size, num_channels, kernel_size=2, dropout=0.2):
        super().__init__()
        self.network = TCNBlock(input_size, num_channels, kernel_size, dropout)
        
    def forward(self, x):
        # x shape: (batch, seq_len, features)
        return self.network(x)
```

**Best For**: 
- Medium-length sequences (50-500 timesteps)
- When interpretability of feature importance needed
- Faster training than RNNs

---

### TFT (Temporal Fusion Transformer)

**Key Features**:
- Handles static + time-varying features
- Variable selection networks
- Multi-head attention for temporal patterns
- Quantile outputs for uncertainty

```python
# Key inputs
static_features = [...]  # Asset characteristics
known_future = [...]     # Calendar, planned events
observed_past = [...]    # Prices, volumes
```

**Best For**:
- Mixed feature types (static + dynamic)
- Multi-horizon forecasting
- When uncertainty quantification needed

---

### N-BEATS (Neural Basis Expansion Analysis)

**Key Features**:
- Fully interpretable architecture
- Decomposes into trend + seasonality
- No attention, pure MLP blocks

```python
# Each block produces:
# - Trend component (polynomial fitting)
# - Seasonal component (Fourier series)
# - Residual passed to next block
```

**Best For**:
- Univariate forecasting
- When interpretability is critical
- Baseline for more complex models

---

### PatchTST (Patch-based Time Series Transformer)

**Key Features**:
- Patches time series into segments
- Channel independence (each variate processed separately)
- Standard transformer encoder on patches

```python
# Patching parameters
patch_len = 16   # Length of each patch
stride = 8       # Overlap between patches
# Sequence of 96 → (96-16)/8 + 1 = 11 patches
```

**Why it works**:
- Local semantic information preserved within patches
- Reduced sequence length → efficient attention
- Channel independence prevents feature dilution

**Best For**:
- Long-sequence forecasting (96+ timesteps)
- Multivariate time series
- Current SOTA for many benchmarks

---

### LSTM/GRU Variants

**Standard LSTM**:
```python
lstm = nn.LSTM(
    input_size=features,
    hidden_size=128,
    num_layers=2,
    dropout=0.2,
    bidirectional=True  # Use past context only for inference
)
```

**ConvLSTM** (spatiotemporal):
- Convolutions instead of matrix multiplications
- Good for orderbook grid data

**Best For**:
- Shorter sequences (<100 timesteps)
- When online learning needed (RNNs update efficiently)
- Legacy systems (widely deployed)

---

### Attention-Based Architectures

**Informer**:
- ProbSparse attention reduces O(n²) → O(n log n)
- Distilling captures long-term dependencies
- Good for very long sequences (1000+)

**Autoformer**:
- Decomposition block (trend/seasonal)
- Auto-correlation mechanism
- Better for seasonal patterns

**FedFormer**:
- Frequency enhanced decomposition
- Operates in Fourier domain
- Efficient for periodic patterns

---

### Hybrid Approaches

**CNN + Attention**:
```python
# CNN extracts local patterns
features = cnn_encoder(x)
# Attention captures global dependencies
output = attention(features)
```

**HMM + Neural**:
- HMM for regime detection (discrete states)
- Neural network for within-regime prediction
- Switches based on inferred state

**Ensemble Methods**:
- Model averaging across architectures
- Stacking with meta-learner
- Bayesian model averaging

---

### Architecture Selection Guide

| Problem Type | Recommended | Why |
|-------------|-------------|-----|
| Short horizon (<24h) | TCN, LSTM | Fast inference, good local patterns |
| Medium horizon (1-7d) | PatchTST, TFT | Balance of local/global |
| Long horizon (>7d) | Informer, Autoformer | Efficient long-range modeling |
| Mixed features | TFT | Built-in feature handling |
| Interpretability | N-BEATS, TFT | Explicit decomposition |
| Regime-switching | HMM+Neural | Explicit state modeling |
| Uncertainty | TFT (quantiles), DeepAR | Probabilistic outputs |

---

### Practical Tips

1. **Normalization**: Always normalize per-asset, not globally
2. **Position embeddings**: Essential for transformers, use relative
3. **Masking**: Ensure causal masking in training and inference
4. **Sequence length**: Match to characteristic time of signal
5. **Multi-scale**: Consider multi-resolution inputs (1h + 4h + 1d)
6. **Feature importance**: Use attention weights or integrated gradients

---

### Common Pitfalls

❌ **Lookahead bias**: Future information in training
✅ Use causal masks, lagged features only

❌ **Non-stationarity**: Training on bull, testing on bear
✅ Walk-forward validation, regime-aware training

❌ **Overfitting**: Too many parameters for data size
✅ Regularization, early stopping, simpler baselines first

❌ **Ignoring transaction costs**: High turnover strategies
✅ Include costs in loss function or as constraint
