"""Evaluate a trained PPO checkpoint over a number of rollouts.

Usage:
    python scripts/evaluate.py --ckpt runs/ppo/ckpt.pt --episodes 50
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from pcrl_microgrid.agent.policy import GaussianPolicy
from pcrl_microgrid.agent.ppo import ValueNetwork
from pcrl_microgrid.env.microgrid_env import EnvConfig, MicrogridEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = MicrogridEnv(EnvConfig(seed=args.seed))
    policy = GaussianPolicy(state_dim=env.observation_space.shape[0], action_dim=5)
    state = torch.load(args.ckpt, map_location="cpu")
    policy.load_state_dict(state["policy"])
    policy.eval()

    rewards, viol_rates, soh_finals = [], [], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        ep_reward = 0.0
        ep_viol = 0.0
        steps = 0
        for _ in range(env.cfg.horizon_steps):
            s = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                mean, _ = policy(s)
            action = GaussianPolicy.transform_action(mean).numpy()
            obs, reward, terminated, _, info = env.step(action)
            ep_reward += reward
            ep_viol += float(info["constraint_cost"] > 0)
            steps += 1
            if terminated:
                break
        rewards.append(ep_reward)
        viol_rates.append(ep_viol / steps)
        soh_finals.append(env.aging.state.soh)

    print(f"Episodes: {args.episodes}")
    print(f"  Mean reward:      {np.mean(rewards):+.3f}  (std {np.std(rewards):.3f})")
    print(f"  Mean violation:   {np.mean(viol_rates) * 100:.2f}%")
    print(f"  Mean final SOH:   {np.mean(soh_finals):.4f}")


if __name__ == "__main__":
    main()
