# Event Horizon Hunter

Mallorn Astronomical Classification Challenge blueprint implemented as a hybrid Physics-Deep Learning system for TDE discovery.

## Roadmap

1. **Week 1 - Data foundation**: cleaning, extinction correction, Luptitudes, physics-driven augmentations.
2. **Week 2 - Feature extractor + XGBoost baseline**: generate `features.csv`, train CatBoost/XGBoost (Focal Loss wrapper).
3. **Week 3 - Deep sequence model**: Transformer with Lion + OneCycle, physics-aware embeddings.
4. **Week 4 - Optimization + ensemble**: activate SWA, calibrate probabilities, weighted blend with gradient boosting.

## Repo layout

- `configs/`: YAML configs for experiments.
- `data/`: raw CSVs (not versioned).
- `notebooks/`: exploratory notebooks.
- `src/`: production Python modules.
- `train.py`: master script orchestrating the stages.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py --config configs/hybrid.yaml
```

## Physics blueprint (Event Horizon Hunter)

1. **Data foundation**
   - Extinction correction: $F_{corr} = F_{obs} \times 10^{0.4 A_\lambda}$ using `mwebv` + configurable $R_V$.
   - Luptitudes: $m = -\frac{2.5}{\ln 10}\left[\sinh^{-1}\left(\frac{F}{2b}\right) + \ln b\right]$ keeps noisy/negative fluxes stable.
   - Augmentations: cosmological redshift dilation ($t' = t(1+z)$, flux dimming by distance) plus GP resampling for rare TDEs.
2. **Feature intelligence**
   - Villar/Bazin fits, power-law $t^{-5/3}$ tails with $\alpha$ + $\chi^2$ residuals.
   - Statistical probes: Stetson J/K, color gradient $\Delta(g-r)/\Delta t$, cadence/amp stats.
3. **Model stack**
   - CatBoost (tabular) + Time-Modulated Transformer (sequence) with physics-aware embeddings.
4. **Training engine**
   - Optimizers: Lion, Ranger21, AdEMAMix (EMA mixing) + Gradient Centralization.
   - Scheduler: One Cycle policy + Stochastic Weight Averaging and Focal Loss ($\gamma=2$) for imbalance.
5. **Deployment**
   - Weighted ensemble + rich artifacts in `artifacts/`.

See `train.py` docstring for a narrated flow aligned with the Mallorn challenge blueprint.
"# MALLORN_Astronomical" 
