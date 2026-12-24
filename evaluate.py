"""Closed-loop evaluation with fixed test inputs. No demonstration or target enters ACT."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from act import TASKS, Policy
from sim import load, reached, reset, step
from sim.render import RGB, images

TEST = Path(__file__).resolve().parent / "test"
PLAN = json.loads((TEST / "cases.json").read_text(encoding="utf8"))
GROUPS = ("clean", "mild", "strong")


def predict(policy, render, t, states):
    raw = np.stack([d.qpos[:16] for d in states]).reshape(-1, 2, 8)
    q = np.concatenate([raw[:, :, :6], raw[:, :, 6:].sum(-1, keepdims=True)], axis=-1)
    q = torch.from_numpy(q.reshape(-1, 14).astype("f4")).cuda()
    rgb = torch.from_numpy(images(render, t, states)).cuda()
    chunks = policy(rgb, q).cpu().numpy().reshape(len(states), 32, 2, 7)
    fingers = np.repeat(chunks[:, :, :, 6:] * 0.5, 2, axis=3)
    return np.concatenate([chunks[:, :, :, :6], fingers], axis=3).reshape(
        len(states), 32, 16
    )


def evaluate(t, g, policy, render):
    rows = PLAN["cases"][t][g]
    horizon = PLAN["horizon"][t]
    m0 = load(t)
    models = [copy.copy(m0) if t in ("airpods", "pen") else m0 for _ in rows]
    with np.load(TEST / "initial.npz") as f:
        init, objects, goals = (
            f[t + "_" + key] for key in ("initial_state", "objects", "goal")
        )
    states = [reset(m, t, init[i], objects[i]) for i, m in enumerate(models)]
    with np.load(TEST / "forces.npz") as f:
        forces = [
            f[f"{t}_{g}_{i}"] if r["length"] else None for i, r in enumerate(rows)
        ]
    success = np.ones(len(rows), dtype=bool)
    unsafe = np.zeros(len(rows), dtype=bool)
    history = []
    for k in range(horizon):
        if k % 4 == 0:
            history.append((k, predict(policy, render, t, states)))
            history = [(i, a) for i, a in history if k - i < 32]
        action = np.average(
            [a[:, k - i] for i, a in history],
            axis=0,
            weights=[np.exp(-0.12 * (k - i)) for i, a in history],
        )
        if not np.isfinite(action).all():
            raise ValueError("Non-finite policy output")
        for j, (m, d, r) in enumerate(zip(models, states, rows)):
            if unsafe[j]:
                continue
            i = k - r["start"]
            f = forces[j][i] if 0 <= i < r["length"] else None
            step(m, d, action[j], t, r["focus"], f)
            if not np.isfinite(d.qpos).all() or np.abs(d.qvel).max() > 50:
                unsafe[j] = True
                success[j] = False
            elif k >= horizon - 10:
                success[j] &= reached(t, d, goals[j])
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--group", choices=GROUPS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    render = RGB(batch=80)
    for t in [args.task] if args.task else TASKS:
        policy = Policy(t, "cuda")
        for g in [args.group] if args.group else GROUPS:
            results = evaluate(t, g, policy, render)
            print(
                f"{t:8} {g:7} {results.sum()}/{len(results)}  {100 * results.mean():.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
