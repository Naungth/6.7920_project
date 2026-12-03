"""PPO on FetchPush: a residual on a frozen BC policy (--bc), or from scratch."""

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import tyro
from torch.utils.tensorboard import SummaryWriter

from envs import ACT_DIM, HORIZON, NOMINAL, OBS_DIM, make_envs, shift_of
from evaluate import run_episodes
from residual import ResidualAgent, ResidualWrapper, load_base

EVAL_SEED = 1_000_000  # evaluate.py holds out 2_000_000 and up


@dataclass
class Args:
    exp_name: Optional[str] = None
    """run directory under runs/"""
    seed: int = 1
    bc: Optional[str] = None
    """frozen BC checkpoint; None trains from scratch"""
    residual_scale: float = 0.1
    """alpha; forced to 1 when training from scratch"""
    block_noise: float = 0.0
    """std of the observed block position noise in metres"""
    friction: float = 1.0
    """multiplier on the block-table sliding friction"""
    mass: float = 1.0
    """multiplier on the block mass"""
    delay: int = 0
    """action delay in steps"""
    checkpoint: Optional[str] = None
    """resume from this checkpoint; repeat the original flags"""

    total_timesteps: int = 1_000_000
    num_envs: int = 40
    """episodes per iteration; the batch is num_envs * 50 steps"""
    num_workers: int = 4
    """env processes, about 100 MB each plus 10 MB per env; more is faster. Does not change results"""
    learning_rate: float = 3e-4
    critic_learning_rate: float = 1e-3
    actor_warmup: int = 5
    """iterations of linear actor lr warmup, so the critic learns first; 0 disables"""
    init_logstd: float = -1.0
    learn_std: bool = False
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 8
    update_epochs: int = 10
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 1.0
    max_grad_norm: float = 1.0
    target_kl: float = 0.1

    eval_freq: int = 10
    """iterations between evaluations and checkpoints"""
    eval_episodes: int = 120


def cosine_with_warmup(step, warmup, total):
    """learning rate multiplier"""
    if step < warmup:
        return step / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def compute_gae(rewards, values, gamma, lam):
    """Advantages for (HORIZON, num_envs) whole episodes; the value after the last step is 0."""
    advantages, last, next_value = torch.zeros_like(rewards), 0.0, 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_value - values[t]
        advantages[t] = last = delta + gamma * lam * last
        next_value = values[t]
    return advantages


def atomic_save(obj, path):
    """a kill mid-write leaves the previous file intact"""
    torch.save(obj, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def train(args):
    if args.bc is None:
        args.residual_scale = 1.0
    batch_size = args.num_envs * HORIZON
    num_iterations = args.total_timesteps // batch_size
    run_dir = f"runs/{args.exp_name or f'ppo_s{args.seed}_{int(time.time())}'}"

    torch.manual_seed(args.seed)
    envs = make_envs(args.num_envs, num_workers=args.num_workers, **shift_of(vars(args)))
    envs = ResidualWrapper(envs, load_base(args.bc), args.residual_scale)
    agent = ResidualAgent(args.init_logstd, args.learn_std)
    actor_params = [*agent.actor_mean.parameters(), agent.actor_logstd]
    optimizer = torch.optim.AdamW([dict(params=actor_params), dict(params=agent.critic.parameters())],
                                  eps=1e-5, weight_decay=1e-6)

    start_iteration, best_success = 1, -1.0
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        old = {**NOMINAL, **ckpt["args"]}  # checkpoints from before a shift existed ran it at its nominal value
        for k in ("bc", "residual_scale", *NOMINAL):
            if old[k] != getattr(args, k):
                raise ValueError(f"{k} is {getattr(args, k)} but the checkpoint used {old[k]}")
        agent.load_state_dict(ckpt["agent"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iteration, best_success = ckpt["iteration"], ckpt["best_success"]

    writer = SummaryWriter(run_dir)
    with open(f"{run_dir}/args.json", "w") as f:
        json.dump(vars(args), f, indent=1)
    writer.add_text("args", str(vars(args)))

    def evaluate_and_save(iteration):
        nonlocal best_success
        step = (iteration - 1) * batch_size
        metrics = {k: v.mean().item() for k, v in run_episodes(envs, agent.get_mean, args.eval_episodes, EVAL_SEED).items()}
        for k, v in metrics.items():
            writer.add_scalar(f"eval/{k}", v, step)
        print(f"step {step}: " + "  ".join(f"{k} {v:.3f}" for k, v in metrics.items()), flush=True)
        # learning curve for analyze.py; a resumed run repeats its first step, and analyze.py keeps the last
        with open(f"{run_dir}/eval.jsonl", "a") as f:
            f.write(json.dumps(dict(step=step, **metrics)) + "\n")
        is_best = metrics["success_at_end"] > best_success
        best_success = max(best_success, metrics["success_at_end"])
        state = dict(agent=agent.state_dict(), optimizer=optimizer.state_dict(), iteration=iteration,
                     best_success=best_success, args=vars(args))
        atomic_save(state, f"{run_dir}/last_ckpt.pt")
        if is_best:
            atomic_save(state, f"{run_dir}/best_ckpt.pt")

    obs = torch.zeros(HORIZON, args.num_envs, OBS_DIM + ACT_DIM)
    actions = torch.zeros(HORIZON, args.num_envs, ACT_DIM)
    logprobs, rewards, values = (torch.zeros(HORIZON, args.num_envs) for _ in range(3))

    for iteration in range(start_iteration, num_iterations + 1):
        start_time = time.time()
        if (iteration - 1) % args.eval_freq == 0:
            evaluate_and_save(iteration)

        # lr from the iteration, so resuming needs no scheduler state
        for group, lr, warmup in zip(optimizer.param_groups, (args.learning_rate, args.critic_learning_rate),
                                     (args.actor_warmup, 0)):
            group["lr"] = lr * cosine_with_warmup(iteration - 1, warmup, num_iterations)

        # seeded by iteration, so a resumed run matches an uninterrupted one
        seeds = np.random.SeedSequence([args.seed, iteration]).generate_state(args.num_envs + 1).tolist()
        torch.manual_seed(seeds.pop())

        # rollout: one whole episode per env
        next_obs, _ = envs.reset(seed=seeds)
        for t in range(HORIZON):
            obs[t] = next_obs
            with torch.no_grad():
                actions[t], logprobs[t], _, values[t] = agent.get_action_and_value(next_obs)
            next_obs, reward, *_ = envs.step(actions[t])
            rewards[t] = reward + 1  # {-1, 0} to {0, 1}; same optimal policy at a fixed horizon

        agent.reward_norm.update(rewards)
        advantages = compute_gae(agent.reward_norm(rewards, center=False), values, args.gamma, args.gae_lambda)
        b_obs, b_actions = obs.flatten(0, 1), actions.flatten(0, 1)
        b_logprobs, b_advantages, b_returns = logprobs.flatten(), advantages.flatten(), (advantages + values).flatten()

        # update
        stop = False
        for _ in range(args.update_epochs):
            for mb in torch.randperm(batch_size).chunk(args.num_minibatches):
                _, logprob, entropy, value = agent.get_action_and_value(b_obs[mb], b_actions[mb])
                logratio = logprob - b_logprobs[mb]
                ratio = logratio.exp()
                approx_kl = ((ratio - 1) - logratio).mean().item()
                if approx_kl > args.target_kl:
                    stop = True
                    break

                adv = b_advantages[mb]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pg_loss = -torch.min(adv * ratio, adv * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                v_loss = 0.5 * ((value - b_returns[mb]) ** 2).mean()
                loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()
            if stop:
                break
        # after the update, so one iteration never mixes two normalizations
        agent.obs_norm.update(obs[..., :OBS_DIM])

        step = iteration * batch_size
        explained_var = 1 - (b_returns - values.flatten()).var() / (b_returns.var() + 1e-8)
        for k, v in {"train/success_at_end": rewards[-1].mean(), "train/return": (rewards - 1).sum(0).mean(),
                     "losses/policy": pg_loss, "losses/value": v_loss, "losses/approx_kl": approx_kl,
                     "losses/explained_variance": explained_var, "charts/actor_lr": optimizer.param_groups[0]["lr"],
                     "charts/sps": batch_size / (time.time() - start_time)}.items():
            writer.add_scalar(k, torch.as_tensor(v).item(), step)

    evaluate_and_save(num_iterations + 1)
    writer.close()
    envs.close()


if __name__ == "__main__":
    train(tyro.cli(Args))
