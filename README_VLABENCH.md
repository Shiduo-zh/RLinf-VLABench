# RLinf × VLABench Integration

This document describes how to run reinforcement learning fine-tuning on [VLABench](https://github.com/OpenDriveLab/VLABench) tasks using RLinf. VLABench is a comprehensive benchmark for Vision-Language-Action models featuring 38 task series spanning everyday manipulation, common-sense reasoning, and semantic instruction following — all built on MuJoCo/dm_control.

## Installation

### Step 1: Install RLinf with VLABench dependencies

```bash
cd /path/to/RLinf
bash requirements/install.sh embodied --model openpi --env vlabench
```

This script installs the `[embodied]` extra, the π₀/π₀.₅ model stack, and VLABench (including its MuJoCo dependencies and 3D assets).

### Step 2: Download VLABench assets

VLABench requires 3D mesh assets that are not bundled in the repository. After installing:

```bash
cd /path/to/VLABench
python scripts/download_assets.py
```

### Step 3: Verify the environment variable

VLABench auto-sets `VLABENCH_ROOT` on import. Verify it points to your VLABench installation:

```bash
python -c "import VLABench; import os; print(os.getenv('VLABENCH_ROOT'))"
```

## Running Training

### PPO with π₀ on a single node

```bash
cd examples/embodiment
bash run_embodiment.sh vlabench_ppo_openpi
```

This runs:

```bash
python train_embodied_agent.py \
  --config-path config/ \
  --config-name vlabench_ppo_openpi \
  runner.logger.log_path=../results
```

### Overriding task and environment count

```bash
python train_embodied_agent.py \
  --config-path config/ \
  --config-name vlabench_ppo_openpi \
  "env.train.task_names=[select_fruit_series,select_toy_series]" \
  "env.eval.task_names=[select_fruit_series,select_toy_series]" \
  env.train.total_num_envs=16 \
  env.eval.total_num_envs=8
```

## Configuration

### Top-level training config

The main config is at `examples/embodiment/config/vlabench_ppo_openpi.yaml`. Key sections to edit:

```yaml
env:
  train:
    task_names:
      - select_fruit_series   # Task series to train on
    total_num_envs: 8         # Parallel environments
    max_episode_steps: 100    # Episode truncation length
    random_init: True         # Randomize layout/texture per reset

  eval:
    task_names:
      - select_fruit_series
    total_num_envs: 4
    random_init: False        # Deterministic eval episodes

actor:
  model:
    model_path: "/path/to/model/pi0-vlabench-sft"  # SFT checkpoint to fine-tune
```

### Env config parameters

The env config template is at `examples/embodiment/config/env/vlabench.yaml`.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `task_names` | List of VLABench task series | `[select_fruit_series]` |
| `total_num_envs` | Number of parallel environments | set at top level |
| `max_episode_steps` | Episode truncation limit (overridden by `task_config.json` if set) | `100` |
| `max_steps_per_rollout_epoch` | Steps collected per rollout epoch | `100` |
| `auto_reset` | Auto-reset environments on episode end | `False` |
| `ignore_terminations` | Treat terminations as truncations | `False` |
| `random_init` | Randomize object layout/textures per reset | `True` |
| `is_eval` | Evaluation mode flag | `False` |
| `use_rel_reward` | Use reward difference (avoids double-counting) | `True` |
| `reward_coef` | Scale factor applied to the success reward | `1.0` |
| `group_size` | Envs per action chunk group | `1` |

### Multi-task training

When `task_names` contains multiple entries, environments are assigned by cycling:

```
env_0 → task_names[0]
env_1 → task_names[1]
env_2 → task_names[0]  ← wraps around
...
```

For balanced sampling, set `total_num_envs` to a multiple of `len(task_names)`.

## Available Tasks

VLABench provides 38 task series across 6 evaluation tracks:

### Primitive Selection
`select_fruit_series`, `select_toy_series`, `select_drink_series`, `select_book_series`, `select_ingredient_series`, `select_painting_series`, `select_mahjong_series`, `select_poker_series`, `select_billiards_series`, `select_chemistry_tube_series`

### Clustering / Sorting
`cluster_billiards`, `cluster_toy`, `cluster_drink`, `cluster_dessert`, `cluster_book`, `cluster_ingredients`

### Sequential Manipulation
`get_coffee_series`, `make_juice_series`, `cook_dishes`, `add_condiment_series`, `insert_flower_series`, `hammer_nail_series`, `hang_picture_on_specific_nail`, `book_rearrange`, `heat_food_series`, `cool_drink_series`, `store_food`, `rearrange_tube`, `take_chemistry_experiment`, `set_dining_table_series`, `set_study_table_series`

### Reasoning / Games
`texas_holdem_series`, `play_mahjong`, `play_snooker`, `play_math_game`, `seesaw_series`, `physical_qa_series`, `find_unseen_object`

## Observations and Reward

### Observations

Each environment step returns a dict with:

| Key | Shape | Description |
|-----|-------|-------------|
| `primary_images` | `[N, H, W, 3]` | RGB from main camera (camera 0), uint8 |
| `wrist_images` | `[N, H, W, 3]` | RGB from wrist camera (last camera), uint8 |
| `joint_states` | `[N, D_q]` | Robot joint positions |
| `ee_states` | `[N, 7]` | End-effector position (3) + quaternion (4) |
| `task_descriptions` | `list[str]` | Task series name per environment |

### Reward

VLABench uses a **binary sparse reward**: `reward_coef` is returned when the task's success condition is satisfied (episode termination). With `use_rel_reward: True` (default), the reward is the *difference* from the previous step to avoid repeated reward accumulation in chunk-level rollouts.

## Architecture

### Environment stack

```
VLABenchEnv              (rlinf/envs/vlabench/vlabench_env.py)
  └─ VLABenchSubprocEnv  (subprocess vectorization, venv.py)
       └─ VLABenchSubprocEnvWorker  (per-env subprocess)
            └─ VLABenchGymWrapper   (dm_control → gym 4-tuple adapter)
                 └─ LM4ManipDMEnv   (dm_control composer.Environment)
                      └─ LM4ManipBaseTask  (task logic + success conditions)
```

**`VLABenchGymWrapper`** is the key adapter: VLABench's `LM4ManipDMEnv.step()` returns a dm_control `TimeStep` namedtuple. The wrapper converts this to an `(obs, reward, done, info)` 4-tuple and calls `env.get_observation(require_pcd=False)` to extract the RGB image and state dict used for RL.

### Data flow

```
EnvWorker.interact()
  → VLABenchEnv.chunk_step(chunk_actions)
      for each step in chunk:
          → VLABenchSubprocEnv.step()       [subprocess IPC]
              → VLABenchGymWrapper.step()
                  → LM4ManipDMEnv.step()
                  → LM4ManipDMEnv.get_observation()
          → _wrap_obs()                     [extract + stack to tensors]
          → _calc_step_reward()             [reward_coef on termination]
  → returns (obs, rewards, terminations, truncations, infos)
  → sent via Channel to RolloutWorker / ActorWorker
```

## Notes

- **CPU-only environments**: VLABench runs MuJoCo physics on CPU in subprocesses. The `actor` and `env` workers can share the same GPUs without conflict.
- **Subprocess isolation**: Each environment runs in a dedicated subprocess to avoid MuJoCo state leakage. This means spawning `total_num_envs` subprocesses — keep this in mind for memory budget.
- **Reset time**: VLABench resets are slow (~10 `reset_wait_step` physics iterations to settle the scene). This is normal and does not indicate a hang.
- **Task difficulty**: Start with primitive selection tasks before multi-step composite tasks. Selection tasks have a single success condition; composite tasks require sequenced skill execution.
- **SFT checkpoint**: For best results, first run supervised fine-tuning (SFT) on VLABench demonstrations using `examples/sft/`, then use the SFT checkpoint as the starting point for RL.
