# Architecture

This document describes how the modules in `src/pcrl_microgrid/` fit together
and how a single control step flows through them. It mirrors Figure 2 of the
paper.

## Layered view

```
┌─────────────────────────────────────────────────────────────────┐
│  Forecast layer       forecast/quantile.py  (TFT stub)          │
│                       smpc/scenarios.py     (Wasserstein reduce)│
└──────────────────────────────┬──────────────────────────────────┘
                               │ scenario tree Ω
┌──────────────────────────────▼──────────────────────────────────┐
│  Decision layer       agent/policy.py        (πθ Gaussian)      │
│                       agent/physics_loss.py  (Lphy, eq. 17)     │
│                       agent/ppo.py           (constrained PPO)  │
└──────────────────────────────┬──────────────────────────────────┘
                               │ a = (w1..w4, α)
┌──────────────────────────────▼──────────────────────────────────┐
│  Safety layer         cbf/input_cbf.py       (eq. 23, QP)       │
└──────────────────────────────┬──────────────────────────────────┘
                               │ a_safe (projected action)
┌──────────────────────────────▼──────────────────────────────────┐
│  Control layer        smpc/differentiable_layer.py (eq. 12)     │
│                                                  (cvxpylayers)  │
└──────────────────────────────┬──────────────────────────────────┘
                               │ u* (inverter setpoints)
┌──────────────────────────────▼──────────────────────────────────┐
│  Plant + twin layer   microgrid/distflow.py  (linearized DistF) │
│                       microgrid/ieee33.py    (33-bus topology)  │
│                       battery/ecm.py         (eq. 5)            │
│                       battery/thermal.py     (eq. 6)            │
│                       battery/aging.py       (eq. 7-10)         │
│                       battery/ukf.py         (joint state-θ UKF)│
└──────────────────────────────┬──────────────────────────────────┘
                               │ measurements + adversary corruption
┌──────────────────────────────▼──────────────────────────────────┐
│  Cyber layer          cyber/fdi.py           (attack generators)│
│                       cyber/cusum.py         (eq. 29 detector)  │
└──────────────────────────────┬──────────────────────────────────┘
                               │ z_atk, residual back to decision layer
                               └─→ feedback to policy state
```

## Single control-step flow

For one EMS step (Δt = 15 minutes):

1. **Observe.** The `MicrogridEnv.step()` builds the state vector `s_t`
   from the digital twin's current SOC, SOH, core temperature, and the
   most recent forecast quantiles.

2. **Sample action.** `GaussianPolicy.sample(s_t)` returns the unprojected
   raw action and its log-probability. The transformation
   `transform_action(raw)` maps to `(w1, w2, w3, w4, α)` with non-negativity
   and `α ∈ [0.05, 0.35]` enforced via softplus and sigmoid.

3. **Project for safety.** `InputSpaceCBF.project(a, soc)` solves the small
   QP/SOCP from eq. (23). On the IEEE 33-bus testbed this completes in
   0.4–0.7 ms with OSQP warm-starting.

4. **Solve SMPC.** `DifferentiableSMPC.forward(state, action, scenarios)`
   computes the optimal inverter dispatch. The forward pass calls
   `cvxpylayers` which in turn invokes OSQP on the QCQP. With Tikhonov
   regularization `ε = 1e-6` the problem is strongly convex, so the
   minimizer is unique (Lemma 1 in the paper).

5. **Step the twin.** Apply the first-stage dispatch to `SecondOrderECM`,
   `TwoStateThermalModel`, and `CoupledAgingModel`. The joint UKF
   (`JointStateParameterUKF`) updates parameter estimates `(R0, R1, C1, R2, C2)`
   adaptively from the new terminal-voltage and temperature measurements.

6. **Compute physics residual.** `PhysicsResidualLoss` computes `r_v` and `r_b`
   from the twin update and the SMPC's own predictions. This is the
   *triple-use* signal: it (i) regularizes the policy on the next PPO update,
   (ii) contributes to the parametric Lyapunov function, and (iii) feeds
   the CUSUM detector.

7. **Detect attacks.** `CUSUMDetector.step(||r_phy||)` checks for cumulative
   anomaly. If `S(t) > τ` an alarm is raised and the resilient-control
   protocol activates (Section IX-C).

8. **Return reward.** `MicrogridEnv` returns `(s_{t+1}, r_t, info)` to PPO.

After every `T` steps, `ConstrainedPPO.update()` runs the primal-dual
update of eq. (19), backpropagating through the SMPC layer via cached
KKT factorizations.

## Tensor shapes (full configuration)

| Tensor | Shape | Notes |
|---|---|---|
| `state` | `(96-dim,)` | full paper state; toy env uses 6-dim |
| `action` | `(5,)` | `(w1, w2, w3, w4, α)` after softplus/sigmoid |
| `scenarios` | `(20, 24, 66)` | `S × N × 2*n_bus` load + price scenarios |
| `u_p`, `u_q` | `(4,)` | inverter setpoints; `n_inv = 4` on IEEE 33 |
| `v_pred` | `(33,)` | squared bus voltages, p.u. |
| `r_phy` | `(35,)` | stacked voltage (33) + battery (2) residuals |

## Where the paper's claims are tested

| Paper claim | Implementation file | Test file |
|---|---|---|
| Differentiable SMPC layer (V-C) | `smpc/differentiable_layer.py` | `tests/test_smpc_layer.py` |
| Input-space CBF (V-E, eq. 20-23) | `cbf/input_cbf.py` | `tests/test_cbf.py` |
| Physics-residual loss (V-A, B) | `agent/physics_loss.py` | `tests/test_residual.py` |
| Battery digital twin (Sec. VII) | `battery/*.py` | `tests/test_battery.py` |
| Linearized DistFlow (eq. 2) | `microgrid/distflow.py` | `tests/test_distflow.py` |
| CUSUM detector (eq. 29) | `cyber/cusum.py` | `tests/test_residual.py` |
| End-to-end demo | `scripts/reproduce_demo.py` | runs all four headline claims |

## Extension points

- **Real data loaders.** Replace the toy load/price profiles in
  `env/microgrid_env.py::_toy_*` with calls to your preferred data backend
  (Pecan Street, NSRDB, ERCOT, SEC, etc.). The rest of the pipeline is
  data-agnostic.
- **Real TFT.** The `forecast/quantile.py` stub returns Gaussian quantile
  forecasts. Replace with a `pytorch-forecasting` TFT trained on your data.
- **Different feeders.** Implement a new class in `microgrid/` that mimics
  `IEEE33BusFeeder` and exposes `topology`, `controllable_buses`, and
  `s_max_pu`. Everything downstream is topology-agnostic.
- **Different attack models.** Add new dataclasses to `cyber/fdi.py`
  exposing `corrupt(measurement, t) -> measurement'`. The environment will
  dispatch them automatically.

## Performance notes

- **Forward SMPC layer**: ~68 ms on a 10-core CPU at `(N=24, S=20)`.
- **Backward via KKT cache**: ~11 ms (one triangular solve per output
  direction).
- **Input-space CBF QP**: 0.4–0.7 ms with OSQP warm-start.
- **PPO update**: ~0.5 s per minibatch on the toy env (dominated by SMPC
  layer if used in the inner loop).
- **Full-paper training**: 2 × 10⁵ episodes ≈ 48 hours on a single A100.

## Known scaffolding

The following are stubs marked clearly in the README and source:

- `forecast/quantile.py` — Gaussian baseline in lieu of TFT.
- `env/microgrid_env.py` — toy load/price profiles, no real data.
- The full `DifferentiableSMPC` class in `smpc/differentiable_layer.py`
  builds the QCQP correctly but is not exercised end-to-end by the demo
  script (which uses a 5-d toy QP for the gradient-check claim instead).
  Calling the full layer requires a properly-shaped scenario tensor; see
  the docstring for the expected interface.
