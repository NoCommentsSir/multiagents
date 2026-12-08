"""Fly, edit and train a multi-agent cargo mission."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .environment import Delivery, Scene
from .policy import Policy

TRAIN_SEEDS = (11, 23, 37)
TEST_SEEDS = tuple(range(10000, 10050))
MODES = ("control", "polar")
DEFAULT_STEPS = 300_000
ROLLOUT = 512
GAMMA = 0.99
GAE = 0.95


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(scene, mode, seed, steps, folder, architecture="gnn", view=False, random_obstacles=False):
    folder.mkdir(parents=True, exist_ok=False)
    env = Delivery(scene, mode)
    streams = np.random.SeedSequence(seed).spawn(3)
    policy = Policy(np.random.default_rng(streams[0]), architecture, env.agents, scene.obstacle_rays)
    rng = np.random.default_rng(streams[1])
    resets = np.random.default_rng(streams[2])
    obs = reset_training(env, resets, random_obstacles)
    lock = Path("poetry.lock")
    write_json(folder / "run.json", {
        "scene": scene.config, "mode": mode, "train_seed": seed, "steps": steps,
        "algorithm": "parameter-sharing IPPO", "architecture": architecture, "rollout": ROLLOUT,
        "gamma": GAMMA, "gae": GAE, "checkpoint": "last", "random_obstacles": random_obstacles,
        "poetry_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
    })
    start = time.perf_counter()
    with ExitStack() as stack:
        log = stack.enter_context((folder / "training.jsonl").open("w", encoding="utf-8"))
        window = None
        if view:
            from .viewer import launch, show

            window = stack.enter_context(launch(env))
        for offset in range(0, steps, ROLLOUT):
            batch = []
            outcomes = Counter()
            components = Counter()
            for index in range(min(ROLLOUT, steps - offset)):
                tick = time.perf_counter()
                action, raw, value, logp = policy.act(obs, rng)
                if window is not None and window.is_running():
                    with window.lock():
                        next_obs, reward, info = env.step(action)
                    show(window, env, f"IPPO / {architecture.upper()}\n"
                         f"{offset + index + 1:,} / {steps:,} steps",
                         f"{info['reason'] or info['phase']} / {info['seconds']:.2f}s")
                    time.sleep(max(0, scene.control_dt - (time.perf_counter() - tick)))
                else:
                    next_obs, reward, info = env.step(action)
                done = bool(info["reason"])
                batch.append((obs, raw, logp, value, reward, done))
                components.update(info["reward"])
                obs = next_obs
                if done:
                    outcomes[info["reason"]] += 1
                    if window is not None and window.is_running():
                        with window.lock():
                            obs = reset_training(env, resets, random_obstacles)
                    else:
                        obs = reset_training(env, resets, random_obstacles)
            observations, actions, logps, values, rewards, terminals = map(np.asarray, zip(*batch))
            next_value = policy.forward(obs)[2]
            advantages = np.zeros_like(values)
            carry = np.zeros(env.agents)
            for i in reversed(range(len(batch))):
                continuation = 1 - int(terminals[i])
                delta = rewards[i] + GAMMA * continuation * next_value - values[i]
                carry = delta + GAMMA * GAE * continuation * carry
                advantages[i] = carry
                next_value = values[i]
            losses = policy.update(
                np.concatenate(observations), np.concatenate(actions), logps.ravel(),
                advantages.ravel(), (advantages + values).ravel(), rng,
            )
            metrics = {
                "steps": offset + len(batch), "outcomes": outcomes, "reward": components,
                "actor_loss": losses[0], "value_mse": losses[1],
                "elapsed_seconds": time.perf_counter() - start,
            }
            log.write(json.dumps(metrics, allow_nan=False) + "\n")
            log.flush()
            checkpoint = folder / "policy-next.npz"
            policy.save(checkpoint)
            checkpoint.replace(folder / "policy.npz")
            if view or offset == 0 or metrics["steps"] == steps or (offset // ROLLOUT) % 10 == 0:
                print(f"{metrics['steps']:,}/{steps:,} steps | {metrics['elapsed_seconds']:.1f}s", flush=True)


def reset_training(env, rng, random_obstacles):
    seed = int(rng.integers(1_000_000, 2**32))
    if random_obstacles:
        fixed = env.scene.config.get("extra_obstacles", [])
        extra = [[float(rng.uniform(-0.65, 0.65)), float(rng.uniform(1.30, 2.0)), 0.85]]
        env.set_obstacles([*fixed, *extra])
    return env.reset(seed)


def episode(env, seed, policy=None, trajectory=False):
    obs = env.reset(seed)
    frames = [env.frame()] if trajectory else []
    while True:
        action = env.zero_action if policy is None else policy.act(obs)[0]
        obs, _, info = env.step(action)
        if trajectory:
            frames.append(env.frame())
        if info["reason"]:
            row = {key: info[key] for key in ("reason", "phase", "seconds")}
            row.update(eval_seed=seed, success=info["reason"] == "success")
            return row, frames


def compare(scene, folder, steps, profile, architecture):
    folder.mkdir(parents=True, exist_ok=False)
    train_seeds = TRAIN_SEEDS[:1] if profile == "smoke" else TRAIN_SEEDS
    test_seeds = TEST_SEEDS if profile == "final" else (9000, 9001)
    write_json(folder / "protocol.json", {
        "scene": scene.config, "steps": steps, "train_seeds": train_seeds,
        "eval_seeds": test_seeds, "modes": MODES, "profile": profile, "architecture": architecture,
    })
    rows = []
    summary = {}
    for mode in MODES:
        per_seed = []
        recorded = False
        env = Delivery(scene, mode)
        for seed in train_seeds:
            run = folder / f"{mode}-{seed}"
            print(f"{mode} / {seed} / {steps} steps", flush=True)
            train(scene, mode, seed, steps, run, architecture)
            policy = Policy.load(run / "policy.npz", architecture, scene.agents, scene.obstacle_rays)
            results = []
            for test_seed in test_seeds:
                row, frames = episode(env, test_seed, policy, trajectory=not recorded)
                if frames and row["success"]:
                    write_json(folder / f"{mode}-success.json", {
                        "result": dict(train_seed=seed, mode=mode, **row),
                        "scene": scene.config, "frames": frames,
                    })
                    recorded = True
                results.append(row)
                rows.append(dict(mode=mode, train_seed=seed, **row))
            times = [r["seconds"] for r in results if r["success"]]
            per_seed.append({
                "seed": seed, "successes": len(times), "episodes": len(results),
                "success_rate": len(times) / len(results),
                "mean_success_seconds": float(np.mean(times)) if times else None,
                "outcomes": dict(Counter(r["reason"] for r in results)),
            })
        rates = [row["success_rate"] for row in per_seed]
        summary[mode] = {
            "per_seed": per_seed,
            "successes": sum(row["successes"] for row in per_seed),
            "episodes": sum(row["episodes"] for row in per_seed),
            "mean_success_rate": float(np.mean(rates)),
            "sample_std": float(np.std(rates, ddof=1)) if len(rates) > 1 else None,
        }
    summary["polar_minus_control_pp"] = 100 * (
        summary["polar"]["mean_success_rate"] - summary["control"]["mean_success_rate"]
    )
    with (folder / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(folder / "summary.json", summary)


def main():
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("--seed", type=int, default=9000)
    demo.add_argument("--output", type=Path, default=Path("runs/demo.json"))
    experiment = commands.add_parser("compare")
    experiment.add_argument("output", type=Path)
    experiment.add_argument("--steps", type=int)
    profiles = experiment.add_mutually_exclusive_group()
    profiles.add_argument("--smoke", action="store_true")
    profiles.add_argument("--pilot", action="store_true")
    replay = commands.add_parser("replay")
    replay.add_argument("run", type=Path)
    replay.add_argument("--seed", type=int, default=9000)
    replay.add_argument("--output", type=Path, default=Path("runs/replay.json"))
    interactive = commands.add_parser("view", help="live flight and obstacle editor")
    interactive.add_argument("--run", type=Path, help="directory with run.json and policy.npz")
    interactive.add_argument("--seed", type=int, default=9000)
    interactive.add_argument("--layout", type=Path, default=Path("runs/layout.json"))
    training = commands.add_parser("train", help="train one policy with IPPO")
    training.add_argument("output", type=Path)
    training.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    training.add_argument("--seed", type=int, default=11)
    training.add_argument("--mode", choices=MODES, default="polar")
    training.add_argument("--view", action="store_true", help="show rollout collection in MuJoCo")
    training.add_argument("--random-obstacles", action="store_true", help="vary one barrier per episode")
    for command in (experiment, training):
        command.add_argument("--architecture", choices=("gnn", "mlp"), default="gnn")
    animation = commands.add_parser("render")
    animation.add_argument("recording", type=Path)
    animation.add_argument("output", type=Path)
    for command in (experiment, demo, training, interactive):
        command.add_argument("--scene", type=Path)
    args = parser.parse_args(sys.argv[1:] or ["view"])
    if args.command == "render":
        from .visualize import render

        if args.output.suffix.lower() != ".gif":
            parser.error("render output must have a .gif extension")
        render(args.recording, args.output)
        return
    if args.command == "replay" or (args.command == "view" and args.run):
        metadata = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
        scene = Scene(metadata["scene"])
        architecture = metadata.get("architecture", "mlp")
        policy = Policy.load(args.run / "policy.npz", architecture, scene.agents, scene.obstacle_rays)
        if args.command == "view" and args.scene:
            layout = Scene(json.loads(args.scene.read_text(encoding="utf-8")))
            if (layout.agents, layout.obstacle_rays) != (scene.agents, scene.obstacle_rays):
                parser.error("scene and checkpoint must have the same agents and obstacle rays")
            if layout.config.get("observation_frame") != scene.config.get("observation_frame"):
                parser.error("scene and checkpoint must use the same observation frame")
            scene = layout
        if args.command == "view" and "adaptive_route" not in scene.config:
            scene = Scene(dict(scene.config, adaptive_route=True))
        mode = metadata["mode"]
    else:
        scene = Scene(json.loads((args.scene or Path("scene.json")).read_text(encoding="utf-8")))
        policy = None
        mode = "control"
    if args.command == "compare":
        profile = "smoke" if args.smoke else "pilot" if args.pilot else "final"
        steps = args.steps if args.steps is not None else (DEFAULT_STEPS if profile == "final" else 1024)
        if steps < 1:
            parser.error("--steps must be positive")
        compare(scene, args.output, steps, profile, args.architecture)
        return
    if args.command == "train":
        if args.steps < 1:
            parser.error("--steps must be positive")
        train(scene, args.mode, args.seed, args.steps, args.output, args.architecture, args.view,
              args.random_obstacles)
        return
    if args.command == "view":
        from .viewer import Sandbox

        Sandbox(Delivery(scene, mode), args.seed, policy, args.layout).run()
        return
    row, frames = episode(Delivery(scene, mode), args.seed, policy, trajectory=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"result": row, "scene": scene.config, "frames": frames})
    print(json.dumps(row))
    if args.command == "demo" and not row["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
