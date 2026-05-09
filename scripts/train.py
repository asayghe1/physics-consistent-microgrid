"""Constrained PPO training script.

Trains the agent on the toy `MicrogridEnv`. For full-paper experiments,
swap the env loader with one that ingests Pecan Street / NSRDB / ERCOT data.

Usage:
    python scripts/train.py --config configs/train_ppo.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from pcrl_microgrid.agent.physics_loss import PhysicsResidualLoss
from pcrl_microgrid.agent.policy import GaussianPolicy
from pcrl_microgrid.agent.ppo import ConstrainedPPO, PPOConfig, ValueNetwork
from pcrl_microgrid.env.microgrid_env import EnvConfig, MicrogridEnv
from pcrl_microgrid.utils.config import load_yaml_config


def collect_rollout(env: MicrogridEnv, policy: GaussianPolicy, max_steps: int):
    """Run one episode and return the rollout buffers."""
    obs, _ = env.reset()
    states, raws, rewards, costs, dones = [], [], [], [], []
    soc_log, soh_log = [], []
    for _ in range(max_steps):
        s = torch.tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            _, _, raw = policy.sample(s)
        action = GaussianPolicy.transform_action(raw).numpy()
        obs, reward, terminated, truncated, info = env.step(action)
        states.append(s)
        raws.append(raw)
        rewards.append(reward)
        costs.append(info["constraint_cost"])
        dones.append(float(terminated or truncated))
        soc_log.append(info["soc"])
        soh_log.append(info["soh"])
        if terminated or truncated:
            break
    return {
        "states": torch.stack(states),
        "raws": torch.stack(raws),
        "rewards": np.array(rewards, dtype=np.float32),
        "costs": np.array(costs, dtype=np.float32),
        "dones": np.array(dones, dtype=np.float32),
        "soc_log": soc_log,
        "soh_log": soh_log,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default="runs/ppo/ckpt.pt")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    seed = cfg.get("seed", 0)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = MicrogridEnv(EnvConfig(seed=seed))
    state_dim = env.observation_space.shape[0]

    policy = GaussianPolicy(state_dim=state_dim, action_dim=5)
    value = ValueNetwork(state_dim=state_dim)
    physics_loss = PhysicsResidualLoss(env.feeder)

    ppo_cfg = PPOConfig(**{k: v for k, v in cfg.get("ppo", {}).items() if hasattr(PPOConfig, k)})
    trainer = ConstrainedPPO(policy, value, physics_loss, ppo_cfg)

    n_episodes = cfg["ppo"].get("total_episodes", 200)
    horizon = cfg["env"].get("horizon_steps", 96)

    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)

    print(f"Training for {n_episodes} episodes, horizon {horizon}")
    for ep in range(n_episodes):
        rollout = collect_rollout(env, policy, horizon)

        # Build dummy residual_args for the toy env. In production these come
        # from the simulator state at each step.
        n = rollout["states"].shape[0]
        n_inv = len(env.feeder.controllable_buses)
        n_bus = env.feeder.N_BUSES
        residual_args = {
            "u_p": torch.zeros(n, n_inv),
            "u_q": torch.zeros(n, n_inv),
            "v_twin": torch.ones(n, n_bus),
            "soc_predicted": torch.tensor(rollout["soc_log"], dtype=torch.float32),
            "soc_twin": torch.tensor(rollout["soc_log"], dtype=torch.float32),
            "v_t_predicted": torch.full((n,), 3.4),
            "v_t_twin": torch.full((n,), 3.4),
        }

        metrics = trainer.update(
            rollout["states"], rollout["raws"], rollout["rewards"],
            rollout["costs"], rollout["dones"], residual_args,
        )
        if ep % 10 == 0:
            print(
                f"ep={ep:4d}  "
                f"reward={rollout['rewards'].sum():+.3f}  "
                f"policy={metrics['policy_loss']:+.3f}  "
                f"phy={metrics['phy_loss']:.5f}  "
                f"lambda={metrics['lambda_safe']:.3f}  "
                f"mu={metrics['mu_phy']:.3f}"
            )

    torch.save(
        {"policy": policy.state_dict(), "value": value.state_dict()},
        args.checkpoint,
    )
    print(f"Checkpoint saved to {args.checkpoint}")


if __name__ == "__main__":
    main()
