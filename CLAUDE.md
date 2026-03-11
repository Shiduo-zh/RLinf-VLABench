# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

RLinf is a distributed reinforcement learning infrastructure for post-training foundation models. It supports both **Embodied RL** (training VLA models like π₀, OpenVLA in robotic simulators) and **Agentic/Reasoning RL** (GRPO/PPO for LLMs). The framework uses Ray for distributed execution and Hydra for configuration management.

## Commands

### Linting and Formatting
```bash
# Install pre-commit hooks (one-time setup)
pip install pre-commit
pre-commit install --hook-type commit-msg

# Run linter on all files
pre-commit run --all-files

# Direct ruff usage
ruff check rlinf/
ruff format rlinf/
```

### Running Tests
```bash
# Run all unit tests
cd tests/unit_tests && pytest

# Run a single unit test file
cd tests/unit_tests && pytest test_channel.py -v

# Run a single test function
cd tests/unit_tests && pytest test_channel.py::test_function_name -v
```

### Running Training (Embodied RL)
```bash
# Synchronous training (PPO/GRPO with env simulators)
cd examples/embodiment
bash run_embodiment.sh [config_name]   # e.g., maniskill_ppo_openvlaoft

# Async training (SAC)
bash run_async.sh [config_name]

# Direct python invocation with custom config
python train_embodied_agent.py --config-path config/ --config-name maniskill_ppo_openvlaoft \
    runner.logger.log_path=../results
```

### Running Training (Reasoning/LLM RL)
```bash
cd examples/reasoning
bash run_main_grpo_math.sh [config_name]   # e.g., qwen2.5-1.5b-grpo-megatron

# Direct python invocation
python main_grpo.py --config-path config/math/ --config-name qwen2.5-1.5b-grpo-megatron
```

### Running SFT
```bash
cd examples/sft
bash run_embodiment_sft.sh
```

### Installation
```bash
# Core install (reasoning/LLM RL with sglang+vllm)
uv pip install -e ".[sglang-vllm]"

# Embodied RL install (conflicts with sglang-vllm)
uv pip install -e ".[embodied]"

# Real-world robotics
uv pip install -e ".[franka]"
```
Note: `sglang-vllm`, `embodied`, and `franka` extras are mutually exclusive (different `transformers` version requirements).

## Architecture

### Core Abstraction: Workers, Channels, and Clusters

RLinf's distributed system is built on three primitives from `rlinf/scheduler/`:

- **`Worker`** (`scheduler/worker/`): Base class for all distributed components. Workers are Ray actors launched on specific GPUs. All worker subclasses inherit from `Worker` and use `self.log_info/warning/error` for logging.
- **`Cluster`** (`scheduler/cluster/`): Singleton managing Ray cluster resources. Created once per training run via `Cluster(cluster_cfg=cfg.cluster)` or `Cluster(num_nodes=N)`.
- **`Channel`** (`scheduler/channel/`): Async communication channel between worker groups (e.g., `Channel.create("Env")` for env→rollout data flow).
- **`PlacementStrategy`** (`scheduler/placement/`): Controls which GPUs each worker group occupies. Config-driven via `cluster.component_placement` (e.g., `actor: 0-7`, `env: 0-3`).

### Worker Groups

Workers are organized into groups of four types:
1. **Actor workers** (`workers/actor/`): Manage the policy model (FSDP training). Types: `EmbodiedFSDPActor` (PPO/GRPO), `EmbodiedSACFSDPPolicy` (SAC), `AsyncEmbodiedSACFSDPPolicy` (async SAC), `MegatronActorWorker` (large-scale reasoning).
2. **Rollout workers** (`workers/rollout/`): Generate trajectories with the current policy. HuggingFace-based (`hf/`) or inference-server-based (`sglang/`, `vllm/`).
3. **Env workers** (`workers/env/`): Run simulator instances and return observations/rewards. `EnvWorker` (sync) and `AsyncEnvWorker` (async).
4. **Reward workers** (`workers/reward/`): Compute rewards (e.g., LLM-based reward models).

### Runners

Runners (`rlinf/runners/`) orchestrate the training loop by coordinating worker groups:
- `EmbodiedRunner`: Sync PPO/GRPO for embodied tasks
- `AsyncEmbodiedRunner`: Async SAC for embodied tasks
- `ReasoningRunner`: GRPO for LLM reasoning
- `SFTRunner`: Supervised fine-tuning
- `AgentRunner`: Online RL for coding agents

### Hybrid Engines

`rlinf/hybrid_engines/` implements co-located training and inference backends:
- `fsdp/`: PyTorch FSDP (default for embodied)
- `megatron/`: Megatron-LM (large-scale reasoning)
- `sglang/`, `vllm/`: Inference servers for fast rollout generation

### Configuration System

All configs use Hydra + OmegaConf. Training scripts use `@hydra.main()` with `--config-path` and `--config-name`. Config files live in `examples/<task>/config/` and follow a composable pattern with `defaults:` lists (e.g., `env/maniskill_put_on_plate@env.train`, `model/openvla_oft@actor.model`).

Key config sections: `cluster`, `runner`, `algorithm`, `actor`, `rollout`, `env`.

**Important**: Never compute dynamic values in YAML files — do all computation in `rlinf/config.py`'s `validate_cfg()`. Never modify config fields in code at runtime.

### Environment Support

Simulators are registered under `rlinf/envs/` with a subdirectory per simulator (e.g., `maniskill/`, `libero/`, `calvin/`, `vlabench/`). Each implements the environment interface expected by `EnvWorker`.

### Algorithms

`rlinf/algorithms/` contains:
- `advantages.py`: GAE, GRPO advantage computation
- `losses.py`: PPO clip loss, GRPO loss, SAC loss, SFT loss
- `rewards/`: Rule-based and model-based reward computation
- `registry.py`: Algorithm registration

### Logging

Outside workers, use:
```python
from rlinf.utils.logging import get_logger
logger = get_logger()
```
Inside `Worker` subclasses, use `self.log_info()`, `self.log_warning()`, `self.log_error()`.

## Key Conventions

- **Python 3.10–3.11** required (3.11 recommended)
- **Code style**: Google Python Style Guide; `ruff` with line length 88, Google docstring convention
- **Docstrings**: Required on all public classes and methods in `rlinf/scheduler/` (enforced by ruff); encouraged elsewhere
- **Type hints**: Required on all functions/methods
- **Commits**: Must include `Signed-off-by:` (`git commit -s`) and follow Conventional Commits format (`feat(scope): description`)
- **Config YAML**: Use existing configs as templates; all values must be static; treat all fields as read-only in code
