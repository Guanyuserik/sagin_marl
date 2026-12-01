from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np
import torch

from sagin_marl.env.config import load_config
from sagin_marl.env.sagin_env import SaginParallelEnv
from sagin_marl.rl.structured_buffer import StructuredRolloutBuffer
from sagin_marl.rl.structured_eval import evaluate_structured_actor_exec_sources
from sagin_marl.rl.structured_factory import build_structured_modules_from_config
from sagin_marl.rl.structured_mappo import StructuredMAPPO
from sagin_marl.rl.structured_train import make_structured_driver_group
from sagin_marl.utils.checkpoint import load_state_dict_forgiving
from scripts.train_joint_mcgae import _force_joint_config

REPO = Path(__file__).resolve().parents[1]
NOMINAL_CFG = REPO / "configs/experiments/more_gus/structured_joint_mcgae_3uav100gu_22clusters_t250.yaml"
SMALL_CFG = REPO / "configs/experiments/phase4_learning_ablation/structured_joint_mcgae_3uav20gu_t250_relational_critic.yaml"


def _make_small_cfg(
    *,
    num_uav: int = 2,
    num_gu: int = 8,
    T_steps: int = 4,
    reward_mode: str = "positive_weighted_workload_level",
    actor_simultaneous_obs_enabled: bool = False,
    exec_accel_source: str = "policy",
    exec_sat_source: str = "policy",
    exec_bw_source: str = "policy",
    train_accel: bool | None = None,
    train_sat: bool | None = None,
    train_bw: bool | None = None,
):
    cfg = load_config(str(SMALL_CFG))
    cfg.num_uav = int(num_uav)
    cfg.num_gu = int(num_gu)
    cfg.users_obs_max = max(int(num_gu), 8)
    cfg.candidate_k = max(int(num_gu), 8)
    cfg.gu_init_num_clusters = min(int(cfg.gu_init_num_clusters), max(int(num_gu), 1))
    cfg.hotspot_subset_size = min(int(cfg.hotspot_subset_size), max(int(num_gu), 1))
    cfg.T_steps = int(T_steps)
    cfg.buffer_size = int(T_steps)
    cfg.reward_mode = str(reward_mode)
    cfg.actor_simultaneous_obs_enabled = bool(actor_simultaneous_obs_enabled)
    cfg.exec_accel_source = str(exec_accel_source)
    cfg.exec_sat_source = str(exec_sat_source)
    cfg.exec_bw_source = str(exec_bw_source)
    cfg.train_accel = train_accel
    cfg.train_sat = train_sat
    cfg.train_bw = train_bw
    cfg.checkpoint_eval_enabled = False
    cfg.critic_compile_enabled = False
    cfg.stage_actor_compile_enabled = False
    cfg.accel_actor_compile_enabled = False
    cfg.sat_actor_compile_enabled = False
    cfg.bw_actor_compile_enabled = False
    from sagin_marl.env.config import _finalize_config

    _finalize_config(cfg)
    return cfg


class AblationSwitchesTests(unittest.TestCase):
    def test_config_ablation_defaults_and_scalability_resize(self):
        cfg_default = load_config(str(NOMINAL_CFG))
        self.assertFalse(bool(getattr(cfg_default, "actor_simultaneous_obs_enabled", True)))
        self.assertEqual(str(cfg_default.reward_mode), "positive_weighted_workload_level")

        from sagin_marl.env.config import _default_queue_ref_per_step, _finalize_config

        cfg_scaled = load_config(str(NOMINAL_CFG))
        cfg_scaled.num_uav = 5
        cfg_scaled.num_gu = 200
        _finalize_config(cfg_scaled)
        self.assertGreaterEqual(int(cfg_scaled.users_obs_max), 200)
        self.assertGreaterEqual(int(cfg_scaled.candidate_k), 200)
        self.assertAlmostEqual(
            float(_default_queue_ref_per_step(cfg_scaled)),
            float(200 * cfg_scaled.task_arrival_rate * cfg_scaled.tau0),
            places=3,
        )

    def test_force_joint_config_preserves_frozen_stages_and_reward(self):
        cfg_motion = _make_small_cfg(
            exec_accel_source="zero",
            train_accel=False,
            actor_simultaneous_obs_enabled=True,
        )
        _force_joint_config(cfg_motion, reward_mode=None)
        self.assertFalse(bool(cfg_motion.train_accel))
        self.assertTrue(bool(cfg_motion.train_sat))
        self.assertTrue(bool(cfg_motion.train_bw))
        self.assertEqual(cfg_motion.exec_accel_source, "zero")
        self.assertTrue(bool(cfg_motion.actor_simultaneous_obs_enabled))

        cfg_queue = _make_small_cfg(
            reward_mode="positive_system_queue_level",
            exec_sat_source="random",
            train_sat=False,
        )
        _force_joint_config(cfg_queue, reward_mode=None)
        self.assertEqual(cfg_queue.reward_mode, "positive_system_queue_level")
        self.assertFalse(bool(cfg_queue.train_sat))
        self.assertEqual(cfg_queue.exec_sat_source, "random")

    def test_positive_system_queue_level_python_env_matches_formula(self):
        cfg_sys = _make_small_cfg(num_uav=2, num_gu=6, T_steps=4, reward_mode="system_queue_level")
        cfg_pos = _make_small_cfg(num_uav=2, num_gu=6, T_steps=4, reward_mode="positive_system_queue_level")
        env_sys = SaginParallelEnv(cfg_sys)
        env_pos = SaginParallelEnv(cfg_pos)
        env_sys.reset(seed=1234)
        env_pos.reset(seed=1234)
        assoc = env_sys._associate_users()
        actions = {}
        for u, agent in enumerate(env_sys.agents):
            bw_alloc = np.zeros(cfg_sys.users_obs_max, dtype=np.float32)
            valid = np.asarray(assoc == u, dtype=bool)
            if np.any(valid):
                bw_alloc[: cfg_sys.num_gu][valid] = 1.0 / float(np.sum(valid))
            actions[agent] = {
                "accel": np.zeros(2, dtype=np.float32),
                "bw_alloc": bw_alloc,
                "sat_select_mask": np.zeros(cfg_sys.num_sat, dtype=np.float32),
            }
            if int(cfg_sys.num_sat) >= int(cfg_sys.N_RF):
                actions[agent]["sat_select_mask"][: int(cfg_sys.N_RF)] = 1.0
        _, rew_sys, _, _, _ = env_sys.step(actions)
        _, rew_pos, _, _, _ = env_pos.step(actions)
        r_sys = float(next(iter(rew_sys.values())))
        r_pos = float(next(iter(rew_pos.values())))
        expected = 1.0 / (1.0 + math.log1p(max(-r_sys, 0.0)))
        self.assertGreater(r_pos, 0.0)
        self.assertLessEqual(r_pos, 1.0)
        self.assertAlmostEqual(r_pos, expected, places=6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_positive_system_queue_level_parity(self):
        device = torch.device("cuda")
        cfg_sys = _make_small_cfg(num_uav=2, num_gu=8, T_steps=4, reward_mode="system_queue_level")
        cfg_pos = _make_small_cfg(num_uav=2, num_gu=8, T_steps=4, reward_mode="positive_system_queue_level")

        summary_sys, rows_sys = evaluate_structured_actor_exec_sources(
            cfg_sys,
            build_structured_modules_from_config(cfg_sys).actor.to(device),
            device=device,
            episodes=2,
            episode_seed_base=5000,
            deterministic=True,
            num_envs=2,
            exec_accel_source="zero",
            exec_sat_source="zero",
            exec_bw_source="uniform",
        )
        summary_pos, rows_pos = evaluate_structured_actor_exec_sources(
            cfg_pos,
            build_structured_modules_from_config(cfg_pos).actor.to(device),
            device=device,
            episodes=2,
            episode_seed_base=5000,
            deterministic=True,
            num_envs=2,
            exec_accel_source="zero",
            exec_sat_source="zero",
            exec_bw_source="uniform",
        )
        self.assertGreater(float(summary_pos["reward_sum"]), 0.0)
        self.assertLessEqual(float(summary_pos["reward_sum"]), float(cfg_pos.T_steps))
        self.assertAlmostEqual(
            float(summary_pos["processed_ratio_eval"]),
            float(summary_sys["processed_ratio_eval"]),
            places=5,
        )
        for row in rows_pos:
            arrivals = float(row["arrival_sum"])
            cons = (float(row["sat_processed_sum"]) + float(row["drop_sum"]) + float(row["terminal_queue_sum"])) / arrivals
            self.assertAlmostEqual(cons, 1.0, places=4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_simultaneous_actor_obs_and_logprob_parity(self):
        device = torch.device("cuda")
        cfg_seq = _make_small_cfg(num_uav=2, num_gu=8, T_steps=4, actor_simultaneous_obs_enabled=False)
        cfg_sim = _make_small_cfg(num_uav=2, num_gu=8, T_steps=4, actor_simultaneous_obs_enabled=True)

        bundle_seq = build_structured_modules_from_config(cfg_seq)
        bundle_sim = build_structured_modules_from_config(cfg_sim)
        bundle_sim.actor.load_state_dict(bundle_seq.actor.state_dict())

        def _collect_once(cfg, bundle):
            actor = bundle.actor.to(device)
            critic = bundle.critic.to(device)
            learner = StructuredMAPPO(
                actor=actor,
                critic=critic,
                gamma=float(cfg.gamma),
                gae_lambda=float(cfg.gae_lambda),
                clip_ratio=float(cfg.clip_ratio),
                value_coef=float(cfg.value_coef),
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
            group = make_structured_driver_group(cfg, num_envs=2, backend="sync", mode="train")
            try:
                learner.bind_native_runtime_contract(group)
                group.reset_many([7000 + slot_idx for slot_idx in range(2)])
                learner.begin_native_rollout(group, rollout_env_steps=int(cfg.T_steps), num_envs=2)
                buf = StructuredRolloutBuffer()
                learner.collect_env_horizon_native_tensor_policy(
                    group,
                    buffer=buf,
                    horizon=int(cfg.T_steps),
                    deterministic=False,
                )
                views = buf.build_rollout_views(device)
                return learner, views.training_view
            finally:
                close_fn = getattr(group, "close", None)
                if callable(close_fn):
                    close_fn()

        _, view_seq = _collect_once(cfg_seq, bundle_seq)
        learner_sim, view_sim = _collect_once(cfg_sim, bundle_sim)
        # Sequential mode updates selected_sat_mask inside slot 0 BEFORE BW runs.
        n_slot0 = 2 * int(cfg_seq.num_uav)
        bw_mask_seq_slot0 = view_seq.stage_batches[2].local_batch.selected_sat_mask[:n_slot0]
        self.assertTrue(bool(bw_mask_seq_slot0.any().item()))
        # Simultaneous mode builds BW obs from pre-motion s_0 where kSlSatSelectionMatrix == -1.
        bw_mask_sim_slot0 = view_sim.stage_batches[2].local_batch.selected_sat_mask[:n_slot0]
        self.assertFalse(bool(bw_mask_sim_slot0.any().item()))

        # Recomputing logprobs on the PyTorch actor must match native rollout old_logprobs.
        rollout_old = view_sim.old_logprobs.detach().clone()
        learner_sim._refresh_actor_old_logprobs_from_training_view(view_sim)
        recomputed = view_sim.old_logprobs.detach().clone()
        max_diff = float(torch.max(torch.abs(rollout_old - recomputed)).item())
        self.assertLess(max_diff, 1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_frozen_motion_and_random_sat_smoke(self):
        device = torch.device("cuda")
        for label, overrides, frozen_prefix in (
            ("fixed_motion", dict(exec_accel_source="zero", train_accel=False), "accel_"),
            ("random_sat", dict(exec_sat_source="random", train_sat=False), "sat_"),
        ):
            cfg = _make_small_cfg(num_uav=2, num_gu=8, T_steps=4, **overrides)
            _force_joint_config(cfg, reward_mode=None)
            bundle = build_structured_modules_from_config(cfg)
            actor = bundle.actor.to(device)
            critic = bundle.critic.to(device)
            learner = StructuredMAPPO(
                actor=actor,
                critic=critic,
                gamma=float(cfg.gamma),
                gae_lambda=float(cfg.gae_lambda),
                clip_ratio=float(cfg.clip_ratio),
                value_coef=float(cfg.value_coef),
                entropy_coef=0.0,
                max_grad_norm=0.5,
                ppo_epochs=1,
                num_mini_batch=1,
                actor_optimizer=torch.optim.Adam(actor.parameters(), lr=3e-4),
                critic_optimizer=torch.optim.Adam(critic.parameters(), lr=3e-4),
                device=device,
                cfg=cfg,
                train_accel=bool(cfg.train_accel),
                train_sat=bool(cfg.train_sat),
                train_bw=bool(cfg.train_bw),
                exec_accel_source=str(cfg.exec_accel_source),
                exec_sat_source=str(cfg.exec_sat_source),
                exec_bw_source=str(cfg.exec_bw_source),
            )
            before = {k: v.detach().clone() for k, v in actor.state_dict().items() if k.startswith(frozen_prefix)}
            group = make_structured_driver_group(cfg, num_envs=2, backend="sync", mode="train")
            try:
                learner.bind_native_runtime_contract(group)
                group.reset_many([8000 + idx for idx in range(2)])
                learner.begin_native_rollout(group, rollout_env_steps=4, num_envs=2)
                buf = StructuredRolloutBuffer()
                learner.collect_env_horizon_native_tensor_policy(
                    group,
                    buffer=buf,
                    horizon=4,
                    deterministic=False,
                )
                views = buf.build_rollout_views(device)
                self.assertEqual(views.training_view.transition_count, 24, msg=label)
            finally:
                close_fn = getattr(group, "close", None)
                if callable(close_fn):
                    close_fn()
            # Frozen stage stays unmodified; unfrozen stages evaluate cleanly.
            for k, orig in before.items():
                self.assertTrue(torch.equal(actor.state_dict()[k], orig), msg=f"{label}:{k}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_zero_shot_scalability_shapes(self):
        device = torch.device("cuda")
        cfg_base = load_config(str(NOMINAL_CFG))
        base_actor = build_structured_modules_from_config(cfg_base).actor.cpu()
        base_state = base_actor.state_dict()

        from sagin_marl.env.config import _finalize_config

        for num_uav, num_gu in ((3, 50), (3, 200), (2, 100), (5, 100)):
            cfg_eval = load_config(str(NOMINAL_CFG))
            cfg_eval.num_uav = num_uav
            cfg_eval.num_gu = num_gu
            cfg_eval.T_steps = 10
            cfg_eval.critic_compile_enabled = False
            cfg_eval.stage_actor_compile_enabled = False
            _finalize_config(cfg_eval)
            scaled_actor = build_structured_modules_from_config(cfg_eval).actor.to(device)
            info = load_state_dict_forgiving(scaled_actor, base_state)
            self.assertEqual(info.get("missing_keys"), [])
            self.assertEqual(info.get("unexpected_keys"), [])
            summary, rows = evaluate_structured_actor_exec_sources(
                cfg_eval,
                scaled_actor,
                device=device,
                episodes=1,
                episode_seed_base=9000,
                deterministic=True,
                num_envs=1,
            )
            self.assertTrue(math.isfinite(float(summary["processed_ratio_eval"])))
            arr = float(rows[0]["arrival_sum"])
            cons = (float(rows[0]["sat_processed_sum"]) + float(rows[0]["drop_sum"]) + float(rows[0]["terminal_queue_sum"])) / arr
            self.assertAlmostEqual(cons, 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
