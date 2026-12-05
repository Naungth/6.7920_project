# Residual RL for pushing under dynamics shift

6.7920 final project: PPO learns a residual on a frozen behavior cloning (BC) policy in FetchPush, `a = clip(a_BC + alpha * u)`.

## Setup

```bash
uv sync
uv run pytest
```

MuJoCo is pinned below 3.12 because `gymnasium-robotics` 1.4.2 crashes on newer versions.

## Run

```bash
uv run python demos.py --out runs/demos.npz                                 # 100 scripted demos
uv run python bc.py --demos runs/demos.npz --out runs/bc.pt                 # base policy
uv run python ppo.py --bc runs/bc.pt --exp-name res_s1                      # residual on BC
uv run python ppo.py --init-logstd 0 --learn-std --exp-name scratch_s1      # PPO from scratch
uv run python ppo.py --init-logstd 0 --learn-std --reward dense --exp-name dense_s1   # from scratch, shaped reward
uv run python evaluate.py --checkpoint runs/res_s1/last_ckpt.pt --out results/res_s1.json
uv run python evaluate.py --bc runs/bc.pt                                   # BC alone
uv run python evaluate.py --scripted                                        # scripted controller
uv run tensorboard --logdir runs
```

Every script takes the shifts `--friction`, `--mass`, `--delay` and `--block-noise`. Examples:

```bash
uv run python ppo.py --bc runs/bc.pt --friction 0.3 --exp-name res_friction0.3_s1
uv run python evaluate.py --bc runs/bc.pt --friction 1 0.5 0.3 --delay 0 1 --out results/bc_grid.json  # every combination
uv run python demos.py --friction 0.3 --out runs/demos_friction0.3.npz      # method (v): BC on shifted demos
uv run python analyze.py --out results/summary.csv --methods results/methods.csv   # per run group; success per method
uv run python plots.py --out figures                                        # report figures and diagrams
cd experiments/<NAME> && uv run python ../../videos.py                      # videos/: a success and a failure per method
```

`bash experiments.sh smoke` runs every stage below with tiny settings (1 seed, 4k steps, 20 episodes) in a temporary directory, in a few minutes and about 1 GB, then checks that every output exists. Use it to check the pipeline end to end; it touches nothing outside that directory.

`bash experiments.sh local` runs every experiment on this machine: demos and BC, BC and scripted baselines on every instance, BC retrained on shifted demos, the PPO grid with ablations, the transfer stage, then `analyze.py` and `plots.py`. The transfer stage (`NAME=<name> bash experiments.sh transfer`, evaluation only, about 20 s per policy and shift) deploys every PPO policy trained at nominal on every shifted instance without training it there (`results/transfer_*.json`); `analyze.py` reports these as the `<method>_zeroshot` columns of `methods.csv` and `plots.py` as `figures/transfer`, against the policies trained under each shift. Every other PPO result is a policy trained and evaluated under the same shift; only BC alone and the scripted controller are otherwise evaluated off their training conditions. Each experiment gets its own folder, `experiments/<NAME>/`, with its `runs/`, `results/`, `logs/`, `figures/` and a `settings.txt` recording the settings and code version of every invocation, so experiments never overwrite each other. `NAME` defaults to the date and time; set it to name an experiment (`NAME=final bash experiments.sh local`). It is resumable: rerun it with the same `NAME` after an interruption; the other stages (`report`, `check`, ...) need `NAME` too. Settings are environment variables listed at the top of the script (`JOBS`, `SEEDS`, `STEPS`, `HARD`, ...). Two runs at once (`JOBS=2`) peak at about 4.5 GB; each extra job adds about 2 GB.

On Engaging, run `NAME=<name> bash experiments.sh prep` and `NAME=<name> bash experiments.sh baselines`, then `NAME=<name> bash experiments.sh cluster` prints one `sbatch` line per run group for `cluster/train.sbatch` (one array task per seed), submitted from the experiment folder.

## Files

- `envs.py`: FetchPush with flat observations and the dynamics shifts
- `demos.py`: scripted controller and demo collection
- `bc.py`: behavior cloning
- `residual.py`: BC policy, residual wrapper, actor-critic
- `ppo.py`: training
- `evaluate.py`: held-out evaluation, same episodes for every policy
- `analyze.py`: steps to 80% success, held-out results and BC success p0 per run group
- `plots.py`: report figures (success of every method, baselines, learning curves, p0 vs gain, jerk, zero-shot transfer) and the method and pipeline diagrams
- `videos.py`: replay videos of held-out episodes, one success and one failure per method

## Development notes

**Episodes and reward**
- Every episode is exactly 50 steps with no early termination. One rollout is one whole episode per env, so there is no done handling or auto-reset; adding termination means changing `compute_gae` and the rollout.
- The value after step 50 is 0 (finite horizon). The observation has no time index, so the critic cannot see how many steps are left. Adding one is untested.
- PPO trains on `reward + 1`, then divides by a running std. `train/return` logs the original reward.
- `--reward dense` trains on minus the block-goal distance (`FetchPushDense-v4`) instead of the sparse reward; `--reward staged` on `envs.staged_reward`, which rewards hovering over a point behind the block, descending to it, then pushing. These are from-scratch baselines with reward shaping (method iii), not the proposal's sparse setting. Success is always `info["is_success"]`, the same as `reward == 0` for the sparse reward, so evaluation does not depend on the training reward. In pilots (2M steps) neither learned to push: the gripper starts on the goal side of the block and never learned to go around it.
- `--time-feature` gives actor and critic the fraction of the episode left; without it the critic cannot fit a shaped return over a fixed horizon.
- `--curriculum` is a start-state curriculum for training from scratch (`envs.PushEnv.place_gripper`): before most training episodes, a small controller lifts the gripper over the block and sets it down behind it (the far side from the goal), so the policy only has to push; the allowed angle around the block widens toward the usual start as training success passes `--curriculum-target`. Block, goal and dynamics are unchanged, and evaluation always uses the usual starts. `--reward push` (`envs.push_reward`: reach the push point, then push) is meant for it.
- `--tanh-mean` squashes the actor mean into the [-1, 1] action box and `--goal-feature` adds the block-to-goal vector to the observation; both are for training from scratch. Without `--tanh-mean`, 15-25% of action components had means outside the box, where every sample clips to the same action and PPO gets no signal.
- From-scratch pilots (FetchPush, 3M steps): the best combination, `--curriculum --reward push --tanh-mean --goal-feature --time-feature --learn-std --init-logstd -0.5 --num-envs 100`, reached 15.5% success on the usual starts with seed 1 but 4.5% (chance is about 6%) with seed 2, and runs with a longer or lower learning-rate schedule stayed at chance. PPO from scratch is not reliable here.

**Memory**
- `make_envs` runs the envs in at most `--num-workers` processes (4 by default, CPUs / `JOBS` in `experiments.sh`, the allocation on Engaging), several envs each, forked from a server that imported only `envs.py`. Each process costs about 100 MB before its first env and each env about 10 MB more. gymnasium's `AsyncVectorEnv` used one spawned process per env, which re-imported torch, so one 40-env run took about 4.8 GB and `experiments.sh local` with two at once ran this 18 GB laptop out of memory (macOS jetsam reports: 126 to 211 Python processes holding 26 GB). One run now takes about 1.5 GB with 4 workers. `experiments.sh local` and `train` refuse to start twice in one directory.
- `num_workers` does not change results: env i gets the same seed in any process. `num_envs` is the PPO batch (episodes per iteration) and does.

**Policies**
- The BC checkpoint is `BCPolicy().state_dict()`, with `obs_mean` and `obs_std` filled from the demos by `bc.py`.
- Demos are nominal dynamics, successful episodes only. The scripted controller is stateless.
- BC sees raw observations. The residual sees its own running-normalized, clipped observation plus the base action.
- From scratch is the same code with a zero base and `residual_scale` forced to 1.

**Shifts**
- All shifts and their nominal values are in `envs.NOMINAL`. A new shift needs a `PushEnv` argument, an entry in `NOMINAL`, and a field of the same name in the `Args` of `ppo.py`, `evaluate.py` and `demos.py`.
- `block_noise` is Gaussian on block position only, redrawn every step. Rotation and velocities stay clean. The proposal does not specify this, so change it if we want a per-episode bias.
- `friction` scales the sliding friction of the table and block geoms. MuJoCo uses the larger of the two geoms' frictions, so the block-table contact changes by exactly this factor while finger-block contact (friction 1) does not.
- `mass` scales the block mass and inertia.
- `delay` executes each action that many steps later, and zeros until then.
- Scripted controller success over 60 held-out episodes: nominal 1.00, friction 0.3 0.45, friction 0.1 0.22, block noise 0.01 m 0.43, delay 1 0.85, delay 2 0.38, and mass 2.5× and 3× both 1.00. Mass barely matters because the gripper is position-controlled and Coulomb sliding deceleration does not depend on mass. Expect the heavy block instance to be close to nominal.
- Checkpoints from before a shift existed load as nominal for that shift.

**Analysis**
- `ppo.py` appends every in-training evaluation to `runs/<run>/eval.jsonl` and writes `args.json`. `analyze.py` takes steps to threshold from these, so they come from the noisy 120-episode evaluation. Seeds that never reach the threshold count as infinitely slow in the median.
- `jerk` is the mean norm of the second difference of the commanded xyz action (before any delay), in action units.
- p0 comes from `evaluate.py --bc` outputs in `results/`, matched by BC path and shift.
- `demos.npz` stores `env_steps`, the interaction cost of collecting the demos, for comparing method (v) with the RL budget.

**Evaluation**
- Use `success_at_end`. About 6% of episodes start with the block already at the goal, which inflates `success_once`.
- Seeds from 1,000,000 are for in-training evaluation and from 2,000,000 for held-out evaluation. Demos start at 0; keep them below 1,000,000.
- In-training evaluation uses only 120 episodes and picks `best_ckpt.pt`, so it is noisy and optimistic. Report `evaluate.py` numbers.

**Status**
- Nominal held-out `success_at_end` (500 episodes, one BC seed each): scripted 0.982, BC with 30 demos 0.248, 100 demos 0.452, 300 demos 0.502. We use 100 demos (the proposal said about 30), since BC with 30 is weak even without a shift.
- Hyperparameters are untuned. One seed, 400k steps, `--residual-scale 0.3`, on an earlier BC policy from 30 other demos (not `runs/bc.pt`), nominal dynamics: held-out `success_at_end` went from 0.324 [0.284, 0.366] to 0.384 [0.342, 0.427] over 500 episodes. The intervals overlap, so treat it as a smoke test.
- From scratch with the same budget stayed at about 0.07, the already-solved rate.
- Pilot (1M steps, alpha 0.1, held-out): residual PPO took BC from 0.45 to 0.64 and 0.63 on nominal and from 0.47 to 0.59 and 0.68 at friction 0.3, and was still improving. PPO from scratch stayed at 0.064, the already-solved rate. Hence 2M steps in `experiments.sh`. No run reached 80%.
- BC success is about 0.45 on nominal, friction and mass alike; delay (0.30, 0.15) and block noise (0.16, 0.07) are what lower p0. Hence `HARD=delay2` for the ablations.
- The in-training evaluation episodes differ from the held-out ones (BC: 0.33 vs 0.48 at friction 0.3), so compare learning curves with their own start.
- `cluster/train.sbatch` has only been run locally, not on Engaging. Check the partition name first.

## To do

- Run `NAME=<name> bash experiments.sh local`

## Credits

Adapted from our 6.4210 team project, [6.4210-final](https://github.com/zhizhen-kyle-luo/6.4210-final), which builds on the [ManiSkill](https://github.com/haosulab/ManiSkill) PPO baseline (from [CleanRL](https://github.com/vwxyzjn/cleanrl)) and [ResiP](https://github.com/ankile/robust-rearrangement).
