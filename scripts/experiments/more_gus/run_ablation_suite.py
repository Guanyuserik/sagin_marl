"""Run 5-axis STARS ablation training, held-out evaluation, and zero-shot scalability."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

NOMINAL_CFG = REPO / "configs/experiments/more_gus/structured_joint_mcgae_3uav100gu_22clusters_t250.yaml"
PROTOCOL_CFG = REPO / "configs/experiments/phase4_learning_ablation/structured_joint_mcgae_3uav20gu_t250_relational_critic.yaml"
TEST_BASES = (20421000, 20422000)

VARIANTS: dict[str, dict[str, Any]] = {
    "stars": {},
    "global_only": {
        "critic_value_mode": "global_only",
        "checkpoint_eval_early_stop_enabled": False,
        "checkpoint_eval_stop_on_early_stop": False,
    },
    "simultaneous_actor": {
        "actor_simultaneous_obs_enabled": True,
    },
    "fixed_motion": {
        "train_accel": False,
        "exec_accel_source": "zero",
        "danger_imitation_enabled": False,
        "danger_imitation_coef": 0.0,
    },
    "random_sat": {
        "train_sat": False,
        "exec_sat_source": "random",
    },
    "queue_only": {
        "reward_mode": "positive_system_queue_level",
    },
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    tmp.replace(path)


def build_variant_config(variant: str, *, seed: int) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(VARIANTS)}.")
    from sagin_marl.env.config import _finalize_config, load_config
    from scripts.train_joint_mcgae import _force_joint_config

    cfg = load_config(str(NOMINAL_CFG))
    protocol = yaml.safe_load(PROTOCOL_CFG.read_text())
    for key, value in protocol.items():
        if key.startswith("checkpoint_eval_"):
            setattr(cfg, key, value)
    cfg.checkpoint_eval_fixed_policy = ""
    cfg.seed = int(seed)
    for key, value in VARIANTS[variant].items():
        setattr(cfg, key, value)
    _force_joint_config(cfg, reward_mode=None)
    for key in (
        "critic_compile_enabled",
        "stage_actor_compile_enabled",
        "accel_actor_compile_enabled",
        "sat_actor_compile_enabled",
        "bw_actor_compile_enabled",
    ):
        setattr(cfg, key, False)
    _finalize_config(cfg)
    return asdict(cfg)


def prepare_run(args: argparse.Namespace) -> Path:
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = build_variant_config(args.variant, seed=int(args.seed))
    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False))
    meta = {
        "variant": args.variant,
        "seed": int(args.seed),
        "max_updates": int(args.max_updates),
        "num_envs": int(args.num_envs),
        "rollout_env_steps": int(args.rollout_env_steps),
        "overrides": VARIANTS[args.variant],
        "nominal_config": str(NOMINAL_CFG.relative_to(REPO)),
        "protocol_config": str(PROTOCOL_CFG.relative_to(REPO)),
    }
    _write_json(run_dir / "ablation_meta.json", meta)
    return cfg_path


def cmd_train(args: argparse.Namespace) -> None:
    cfg_path = prepare_run(args)
    run_dir = Path(args.run_dir).resolve()
    train_dir = run_dir / "train"
    cmd = [
        sys.executable,
        str(REPO / "scripts/train_joint_mcgae.py"),
        "--config",
        str(cfg_path),
        "--run_dir",
        str(train_dir),
        "--device",
        "cuda",
        "--num_envs",
        str(int(args.num_envs)),
        "--rollout_env_steps",
        str(int(args.rollout_env_steps)),
        "--return_target",
        "bootstrap_gae",
        "--return_target_schedule",
        "fixed",
        "--max_updates",
        str(int(args.max_updates)),
        "--seed",
        str(int(args.seed)),
        "--save_every",
        str(int(args.save_every)),
        "--disable_torch_compile",
    ]
    if args.resume:
        cmd.extend(["--resume", str(Path(args.resume).resolve())])
    env = dict(os.environ)
    env.setdefault("SAGIN_MARL_SKIP_PRUNE_GC", "1")
    env.setdefault("PYTHONFAULTHANDLER", "1")
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    log_path = run_dir / "train.log"
    print(f"[train] variant={args.variant} seed={args.seed} gpu={args.gpu} -> {run_dir}", flush=True)
    with log_path.open("a") as handle:
        proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"Training exited with rc={proc.returncode}; check {log_path}")


def _evaluate_rows(
    cfg: Any,
    actor: Any,
    *,
    device: Any,
    bases: list[int],
    episodes_per_base: int,
    num_envs: int,
    exec_accel_source: str,
    exec_sat_source: str,
    exec_bw_source: str,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    from sagin_marl.rl.structured_eval import evaluate_structured_actor_exec_sources

    all_rows: list[dict[str, float]] = []
    for base in bases:
        _, rows = evaluate_structured_actor_exec_sources(
            cfg,
            actor,
            device=device,
            episodes=int(episodes_per_base),
            episode_seed_base=int(base),
            deterministic=True,
            num_envs=int(num_envs),
            exec_accel_source=exec_accel_source,
            exec_sat_source=exec_sat_source,
            exec_bw_source=exec_bw_source,
        )
        all_rows.extend(rows)

    n = max(len(all_rows), 1)
    cons_errs = []
    for r in all_rows:
        arr = float(r["arrival_sum"])
        if arr <= 0:
            raise RuntimeError(f"Non-positive arrival_sum in eval row: {r}")
        bal = (float(r["sat_processed_sum"]) + float(r["drop_sum"]) + float(r["terminal_queue_sum"])) / arr - 1.0
        cons_errs.append(abs(bal))
    max_cons_err = max(cons_errs)
    if max_cons_err > 1e-4:
        raise RuntimeError(f"Workload conservation exceeded 1e-4: {max_cons_err}")

    def mean(key: str) -> float:
        return sum(float(r[key]) for r in all_rows) / n

    summary = {
        "episodes": len(all_rows),
        "processed_ratio_eval": mean("processed_ratio_eval"),
        "drop_ratio_eval": mean("drop_ratio_eval"),
        "queue_total_mean_mbit": mean("queue_total_mean") / 1.0e6,
        "d_sys_proxy": mean("D_sys_report"),
        "reward_sum": mean("reward_sum"),
        "collision_episode_fraction": mean("collision_episode_fraction"),
        "max_abs_conservation_err": float(max_cons_err),
    }
    return summary, all_rows


def cmd_eval_heldout(args: argparse.Namespace) -> None:
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from sagin_marl.env.config import load_config
    from sagin_marl.rl.structured_factory import build_structured_modules_from_config
    from sagin_marl.utils.checkpoint import load_state_dict_forgiving

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(str(Path(args.config).resolve()))
    ckpt_paths = [Path(p).resolve() for p in args.checkpoints]
    if args.sweep_dir:
        sweep_dir = Path(args.sweep_dir).resolve()
        ckpt_paths = sorted(sweep_dir.glob("checkpoint_eval_u*.pt"))
        for extra in ("best_checkpoint.pt", "final.pt"):
            if (sweep_dir / extra).exists():
                ckpt_paths.append(sweep_dir / extra)

    results = []
    for ckpt_path in ckpt_paths:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        actor = build_structured_modules_from_config(cfg).actor.to(device).eval()
        info = load_state_dict_forgiving(actor, ckpt.get("actor", ckpt))
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "adapted_keys", "skipped_keys")):
            raise RuntimeError(f"Strict load failed for {ckpt_path}: {info}")
        summary, _ = _evaluate_rows(
            cfg,
            actor,
            device=device,
            bases=list(TEST_BASES),
            episodes_per_base=int(args.episodes_per_base),
            num_envs=int(args.num_envs),
            exec_accel_source=str(getattr(cfg, "exec_accel_source", "policy")),
            exec_sat_source=str(getattr(cfg, "exec_sat_source", "policy")),
            exec_bw_source=str(getattr(cfg, "exec_bw_source", "policy")),
        )
        entry = {
            "checkpoint": ckpt_path.name,
            "update": int(ckpt.get("update", -1) or -1),
            **summary,
        }
        results.append(entry)
        print(
            f"[heldout] {ckpt_path.name}: proc={entry['processed_ratio_eval']:.4f} "
            f"drop={entry['drop_ratio_eval']:.4f} q_mbit={entry['queue_total_mean_mbit']:.2f} "
            f"coll={entry['collision_episode_fraction']:.4f}",
            flush=True,
        )
    _write_json(Path(args.out).resolve(), {"bases": list(TEST_BASES), "results": results})


def _measure_actor_latency_ms_per_slot(cfg: Any, actor: Any, *, device: Any, num_slots: int = 250) -> dict[str, float]:
    import torch

    from sagin_marl.rl.structured_critic import ZeroStructuredCritic
    from sagin_marl.rl.structured_mappo import StructuredMAPPO
    from sagin_marl.rl.structured_train import make_structured_driver_group

    learner = StructuredMAPPO(
        actor=actor,
        critic=ZeroStructuredCritic(device),
        gamma=float(cfg.gamma),
        gae_lambda=float(cfg.gae_lambda),
        clip_ratio=0.2,
        value_coef=0.0,
        entropy_coef=0.0,
        max_grad_norm=0.5,
        ppo_epochs=1,
        num_mini_batch=1,
        actor_optimizer=None,
        critic_optimizer=None,
        device=device,
        cfg=cfg,
        train_accel=True,
        train_sat=True,
        train_bw=True,
        exec_accel_source="policy",
        exec_sat_source="policy",
        exec_bw_source="policy",
    )
    group = make_structured_driver_group(cfg, num_envs=1, backend="sync", mode="eval")
    try:
        group.reset_many([20421000])
        learner.begin_native_rollout(group, rollout_env_steps=int(num_slots), num_envs=1)
        # Warmup once before timing full horizon.
        learner.collect_env_horizon_native_tensor_policy(group, None, horizon=4, deterministic=True)
        group.reset_many([20421000])
        learner.begin_native_rollout(group, rollout_env_steps=int(num_slots), num_envs=1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        learner.collect_env_horizon_native_tensor_policy(group, None, horizon=int(num_slots), deterministic=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        close_fn = getattr(group, "close", None)
        if callable(close_fn):
            close_fn()
    return {
        "slots": int(num_slots),
        "total_rollout_ms": float(elapsed_ms),
        "ms_per_slot_end_to_end": float(elapsed_ms / max(int(num_slots), 1)),
    }


def cmd_eval_scalability(args: argparse.Namespace) -> None:
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from sagin_marl.env.config import _finalize_config, load_config
    from sagin_marl.rl.structured_eval import _fixed_policy_exec_sources
    from sagin_marl.rl.structured_factory import build_structured_modules_from_config
    from sagin_marl.utils.checkpoint import load_state_dict_forgiving

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(Path(args.checkpoint).resolve()), map_location="cpu", weights_only=False)
    actor_state = ckpt.get("actor", ckpt)

    gu_scales = [(3, g, f"u3_g{g}") for g in (50, 100, 150, 200)]
    uav_scales = [(u, 100, f"u{u}_g100") for u in (2, 4, 5)]
    grid = gu_scales + uav_scales
    methods = ["stars", "distributed_queue_c", "maxweight_lyapunov", "uniform"]

    rows_out: list[dict[str, Any]] = []
    for num_uav, num_gu, scale_name in grid:
        cfg = load_config(str(NOMINAL_CFG))
        cfg.num_uav = int(num_uav)
        cfg.num_gu = int(num_gu)
        cfg.users_obs_max = max(100, int(num_gu))
        cfg.candidate_k = max(100, int(num_gu))
        cfg.critic_compile_enabled = False
        cfg.stage_actor_compile_enabled = False
        _finalize_config(cfg)

        actor = build_structured_modules_from_config(cfg).actor.to(device).eval()
        info = load_state_dict_forgiving(actor, actor_state)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "adapted_keys", "skipped_keys")):
            raise RuntimeError(f"Zero-shot weight load mismatch on {scale_name}: {info}")

        latency_stats = _measure_actor_latency_ms_per_slot(cfg, actor, device=device, num_slots=int(cfg.T_steps))
        for method in methods:
            if method == "stars":
                sources = ("policy", "policy", "policy")
            else:
                sources = _fixed_policy_exec_sources(method)
            summary, _ = _evaluate_rows(
                cfg,
                actor,
                device=device,
                bases=list(TEST_BASES),
                episodes_per_base=int(args.episodes_per_base),
                num_envs=int(args.num_envs),
                exec_accel_source=sources[0],
                exec_sat_source=sources[1],
                exec_bw_source=sources[2],
            )
            entry = {
                "scale": scale_name,
                "num_uav": int(num_uav),
                "num_gu": int(num_gu),
                "method": method,
                **(latency_stats if method == "stars" else {}),
                **summary,
            }
            rows_out.append(entry)
            print(
                f"[scale] {scale_name} {method}: proc={entry['processed_ratio_eval']:.4f} "
                f"q_mbit={entry['queue_total_mean_mbit']:.2f} drop={entry['drop_ratio_eval']:.4f}"
                + (
                    f" slot_ms={entry['ms_per_slot_end_to_end']:.2f}"
                    if "ms_per_slot_end_to_end" in entry
                    else ""
                ),
                flush=True,
            )

    _write_json(
        Path(args.out).resolve(),
        {"checkpoint": str(args.checkpoint), "bases": list(TEST_BASES), "results": rows_out},
    )


def cmd_eval_stress(args: argparse.Namespace) -> None:
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from sagin_marl.env.config import _finalize_config, load_config
    from sagin_marl.rl.structured_eval import _fixed_policy_exec_sources
    from sagin_marl.rl.structured_factory import build_structured_modules_from_config
    from sagin_marl.utils.checkpoint import load_state_dict_forgiving

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_cfg = load_config(str(NOMINAL_CFG))
    stress_grid: list[tuple[str, dict[str, Any]]] = [
        ("nominal", {}),
        ("load_1.5x", {"task_arrival_rate": float(base_cfg.task_arrival_rate) * 1.5}),
        ("load_2.0x", {"task_arrival_rate": float(base_cfg.task_arrival_rate) * 2.0}),
        ("access_2MHz", {"b_acc": 2.0e6}),
        ("backhaul_5MHz", {"b_backhaul_per_sat": 5.0e6, "b_sat_total": 5.0e6}),
        ("cpu_25GHz", {"sat_cpu_freq": 2.5e10}),
    ]
    if args.conditions:
        allowed = set(args.conditions)
        stress_grid = [item for item in stress_grid if item[0] in allowed]

    entries: list[dict[str, Any]] = []
    for raw_spec in args.specs:
        # Format: label=config_path::checkpoint_or_fixed_policy
        if "=" not in raw_spec or "::" not in raw_spec:
            raise ValueError(f"Expected spec 'label=config_path::ckpt_or_fixed', got {raw_spec!r}")
        label, rhs = raw_spec.split("=", 1)
        cfg_ref, target = rhs.split("::", 1)
        cfg_template = load_config(str(Path(cfg_ref).resolve()))
        entries.append({"label": label, "cfg_template": cfg_template, "target": target})

    import copy

    rows_out: list[dict[str, Any]] = []
    for cond_name, changes in stress_grid:
        for item in entries:
            label = item["label"]
            target = item["target"]
            cfg = copy.deepcopy(item["cfg_template"])
            for k, v in changes.items():
                setattr(cfg, k, v)
            cfg.critic_compile_enabled = False
            cfg.stage_actor_compile_enabled = False
            _finalize_config(cfg)

            if target.startswith("fixed:"):
                policy_name = target.split(":", 1)[1]
                sources = _fixed_policy_exec_sources(policy_name)
                actor = build_structured_modules_from_config(cfg).actor.to(device).eval()
                ckpt_update = -1
            else:
                ckpt_path = Path(target).resolve()
                ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                actor = build_structured_modules_from_config(cfg).actor.to(device).eval()
                info = load_state_dict_forgiving(actor, ckpt.get("actor", ckpt))
                if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "adapted_keys", "skipped_keys")):
                    raise RuntimeError(f"Strict load failed for {label} ({ckpt_path}): {info}")
                sources = (
                    str(getattr(cfg, "exec_accel_source", "policy")),
                    str(getattr(cfg, "exec_sat_source", "policy")),
                    str(getattr(cfg, "exec_bw_source", "policy")),
                )
                ckpt_update = int(ckpt.get("update", -1) or -1)

            summary, _ = _evaluate_rows(
                cfg,
                actor,
                device=device,
                bases=list(TEST_BASES),
                episodes_per_base=int(args.episodes_per_base),
                num_envs=int(args.num_envs),
                exec_accel_source=sources[0],
                exec_sat_source=sources[1],
                exec_bw_source=sources[2],
            )
            entry = {
                "condition": cond_name,
                "model": label,
                "update": ckpt_update,
                **summary,
            }
            rows_out.append(entry)
            print(
                f"[stress] {cond_name:14s} {label:28s}: proc={entry['processed_ratio_eval']:.4f} "
                f"drop={entry['drop_ratio_eval']:.4f} q_mbit={entry['queue_total_mean_mbit']:7.2f} "
                f"d_sys={entry['d_sys_proxy']:6.2f} coll={entry['collision_episode_fraction']:.4f}",
                flush=True,
            )

    _write_json(Path(args.out).resolve(), {"bases": list(TEST_BASES), "results": rows_out})


def main() -> None:
    parser = argparse.ArgumentParser(description="5-axis ablation & zero-shot scalability runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    p_train.add_argument("--run_dir", required=True)
    p_train.add_argument("--seed", type=int, default=45211)
    p_train.add_argument("--max_updates", type=int, default=700)
    p_train.add_argument("--num_envs", type=int, default=64)
    p_train.add_argument("--rollout_env_steps", type=int, default=250)
    p_train.add_argument("--save_every", type=int, default=25)
    p_train.add_argument("--gpu", type=int, default=None)
    p_train.add_argument("--resume", default=None)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval-heldout")
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--checkpoints", nargs="*", default=[])
    p_eval.add_argument("--sweep_dir", default=None)
    p_eval.add_argument("--episodes_per_base", type=int, default=64)
    p_eval.add_argument("--num_envs", type=int, default=64)
    p_eval.add_argument("--gpu", type=int, default=None)
    p_eval.add_argument("--out", required=True)
    p_eval.set_defaults(func=cmd_eval_heldout)

    p_scale = sub.add_parser("eval-scalability")
    p_scale.add_argument("--checkpoint", required=True)
    p_scale.add_argument("--episodes_per_base", type=int, default=32)
    p_scale.add_argument("--num_envs", type=int, default=32)
    p_scale.add_argument("--gpu", type=int, default=None)
    p_scale.add_argument("--out", required=True)
    p_scale.set_defaults(func=cmd_eval_scalability)

    p_stress = sub.add_parser("eval-stress")
    p_stress.add_argument("--specs", nargs="+", required=True, help="label=config_path::ckpt_or_fixed:<policy>")
    p_stress.add_argument("--conditions", nargs="*", default=None, help="Optional subset of stress condition names")
    p_stress.add_argument("--episodes_per_base", type=int, default=32)
    p_stress.add_argument("--num_envs", type=int, default=32)
    p_stress.add_argument("--gpu", type=int, default=None)
    p_stress.add_argument("--out", required=True)
    p_stress.set_defaults(func=cmd_eval_stress)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
