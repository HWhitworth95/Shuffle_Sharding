# Shuffle-Sharding Gym for LEO Satellite Routing

A minimal Gymnasium environment for studying shuffle sharding as a defence against targeted link flooding in low Earth orbit (LEO) satellite networks. The constellation is modelled with NetworkX; the environment is deliberately small so that the sharding effect can be isolated, measured and extended.

## Overview

Flows (tenants) share a common pool of relay satellites. Each flow is assigned a shard of *k* relays and is served if at least one of them is reachable. An adversary targets a single victim flow and floods the relays in its shard, using reconnaissance that lags by one time step. The defender may reshuffle flows onto new shards at a signalling cost.

Two assignment modes are provided for comparison:

- **Fixed sharding:** the pool is partitioned into *N/k* disjoint groups.
- **Shuffle sharding:** each flow receives a random *k*-of-*N* combination, with pairwise overlap capped at `max_overlap`.

The primary security metric is **blast radius**: the fraction of non-victim flows that lose every relay in their shard.


## Installation

```bash
pip install networkx gymnasium
pip install stable-baselines3   # optional, for training
```

## Quick start

```bash
python shuffle_shard_gym.py
```

This runs Gymnasium's `check_env` and evaluates static and reactive baselines in both modes.

```python
from shuffle_shard_gym import ShuffleShardEnv

env = ShuffleShardEnv(mode="shuffle", n_relays=12, shard_k=3, max_overlap=1)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info)  # victim_served, blast_radius, reshuffle_rate
```

## Environment

| Component | Definition |
|---|---|
| Topology | +Grid constellation (6 planes x 8 satellites); inter-plane links disabled at polar positions, so the graph varies over time |
| Action | `MultiBinary(n_flows)`: 1 reassigns that flow to a new shard |
| Observation | Per flow: fraction of shard relays unreachable, served last step, steps since last reshuffle |
| Reward | Fraction of flows served minus `reshuffle_cost` x fraction reshuffled |
| `info` | `victim_served`, `blast_radius`, `reshuffle_rate` (suitable as a constraint cost for PPO-Lagrangian) |

Routes are recomputed around flooded satellites at every step, so a flow is affected only through the relays in its own shard.

Under fixed sharding, the attack removes the victim's entire group (3 of 15 other flows). Shuffle sharding reduces collateral damage to zero for a static defender. The reactive heuristic over-reshuffles, since flows that share a single relay with the victim also observe a hit; learning to distinguish these cases is the intended task for an RL agent.

## Assumptions and limitations of initial setup

- Flooding a relay is modelled as removing it from the network (all incident links saturated).
- Adversary reconnaissance lags by exactly one step.
- Links are unweighted; propagation delay and capacity are not yet modelled.
- Orbital geometry is abstract (slot indices rather than ephemerides).
