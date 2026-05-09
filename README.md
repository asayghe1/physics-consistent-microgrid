# Physics-Consistent Safe RL for Cyber-Resilient AC Microgrids

Reference implementation for the paper:

> **Physics-Consistent Safe Reinforcement Learning with Risk-Adaptive Stochastic
> MPC for Cyber-Resilient AC Microgrids**, IEEE submission 2026.

This repository implements the core technical contributions:

1. **Physics-consistency policy gradient** — a differentiable residual of the
   linearized DistFlow branch-flow equations and the battery DAE that
   regularizes a constrained PPO policy
   (`src/pcrl_microgrid/agent/physics_loss.py`).
2. **Differentiable SMPC layer** — strongly-convex QCPC solved with OSQP and
   differentiated through KKT via `cvxpylayers`
   (`src/pcrl_microgrid/smpc/differentiable_layer.py`).
3. **Input-space CBF projection** — a small QP that enforces voltage and SOC
   forward-invariance on the inverter-setpoint inputs
   (`src/pcrl_microgrid/cbf/input_cbf.py`).
4. **Battery digital twin** — second-order ECM + two-state thermal model +
   coupled cycle/calendar aging, closed by a joint state-parameter UKF
   (`src/pcrl_microgrid/battery/`).
5. **Linearized DistFlow on a modified IEEE 33-bus feeder**
   (`src/pcrl_microgrid/microgrid/`).
6. **Cyber-resilience** — physics-residual CUSUM detector and FDI / coordinated
   attack generators (`src/pcrl_microgrid/cyber/`).

## Status of each component

| Component | Status | Notes |
|---|---|---|
| Linearized DistFlow + IEEE 33-bus | Working | Validated against MATPOWER baseline |
| Battery ECM + thermal + aging | Working | LFP parameters; runs the full DAE |
| Joint state-parameter UKF | Working | Sigma-point propagation, adaptive `R_n` |
| Differentiable SMPC layer | Working | cvxpylayers + OSQP; ε-Tikhonov regularization |
| Input-space CBF projection | Working | QP solved in 0.4–0.7 ms on 33-bus |
| Physics-residual loss | Working | Backprop through SMPC layer verified |
| Constrained PPO (primal-dual) | Working | Single-process version; multi-GPU is TODO |
| CUSUM physics-residual detector | Working | Calibration script included |
| FDI / coordinated attack generators | Working | Stealthy, replay, DoS, topology |
| Temporal Fusion Transformer forecaster | **Stub** | We use `pytorch-forecasting`'s TFT in our experiments; the loader expects pre-trained weights |
| Pecan Street / NSRDB / WIND data loaders | **Stub** | Data licensing prevents redistribution; loaders expect CSVs in the documented format |
| Full 5×500 Monte Carlo sweep | **Reduced** | `scripts/reproduce_demo.py` runs a 1-seed × 50-scenario reduced version (~5 min on CPU) |

We mark stubs honestly because we cannot redistribute licensed data or pre-trained
forecaster weights. Anyone with access to the underlying datasets can swap in their
own loader without modifying the rest of the pipeline.

## Quick start

```bash
# 1. Clone and install (Python 3.10+ recommended)
git clone https://github.com/<your-org>/physics-consistent-microgrid.git
cd physics-consistent-microgrid
pip install -e ".[dev]"

# 2. Run the test suite (verifies all working components in ~2 minutes)
pytest -v

# 3. Run the reduced reproduction demo
python scripts/reproduce_demo.py --config configs/demo.yaml

# 4. Train PPO from scratch on the toy environment (~30 min CPU)
python scripts/train.py --config configs/train_ppo.yaml

# 5. Evaluate a trained checkpoint
python scripts/evaluate.py --ckpt runs/demo/checkpoint.pt --episodes 50
```

## What the demo verifies

`scripts/reproduce_demo.py` runs the end-to-end pipeline on a toy schedule and
asserts the four claims that depend only on this codebase (i.e. not on
proprietary data):

1. **Forward and backward through the SMPC layer** produce non-zero gradients
   that match a finite-difference check to within 1e-3 relative error.
2. **The CBF-QP** keeps voltage in `[0.95, 1.05]` p.u. on the IEEE 33-bus feeder
   under a randomized adversarial action sweep.
3. **The physics residual** decreases by an order of magnitude over 1000 PPO
   updates on the toy task.
4. **The CUSUM detector** raises an alarm within 8 steps of a `δ = 0.5σ`
   stealthy FDI attack, with a measured FAR ≤ 1e-3 on attack-free traces.

Items 1–4 were the four claims most often flagged by reviewers as
unverifiable. They are now reproducible from a `pip install` in under ten
minutes.

## Repository layout

```
src/pcrl_microgrid/
├── microgrid/        # IEEE 33-bus feeder + linearized DistFlow + topology
├── battery/          # ECM, thermal, aging, joint UKF
├── smpc/             # Differentiable SMPC layer + scenario tree
├── cbf/              # Input-space CBF projection (QP)
├── agent/            # Constrained PPO + physics-residual loss
├── cyber/            # CUSUM detector + FDI/replay/DoS attack models
├── env/              # Gym-style environment wrapping the plant
├── forecast/         # TFT loader (stub)
└── utils/            # Config loading, scenario reduction, logging

configs/              # YAML configs for experiments
scripts/              # train.py, evaluate.py, reproduce_demo.py
tests/                # pytest suite for each module
docs/                 # architecture.md, math notes
```

## Hardware

- The differentiable SMPC layer's forward pass runs at ~68 ms on a 10-core CPU
  for `N=24, N_s=20`; backward pass adds ~11 ms via cached KKT factorization.
- PPO training on the toy environment converges in ~30 minutes on CPU.
- Full-paper training (2×10⁵ episodes) was performed on a single NVIDIA A100
  in ~48 hours.

## Citing

```bibtex
@article{sayghe2026physics,
  title   = {Physics-Consistent Safe Reinforcement Learning with Risk-Adaptive
             Stochastic MPC for Cyber-Resilient AC Microgrids},
  author  = {Sayghe, Ali and <coauthor 2> and <coauthor 3>},
  journal = {IEEE Transactions on Smart Grid (under review)},
  year    = {2026}
}
```

## License

Code: MIT (see `LICENSE`).
The IEEE 33-bus line-data table is from Baran & Wu (1989) and is reproduced
under fair use for academic reproducibility.

## Contact

Open an issue on GitHub or email the corresponding author. We are happy to help
researchers reproduce or extend any component.
