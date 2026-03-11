# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import os
import random
from typing import Optional, Union

import gymnasium as gym
import json
import numpy as np
import torch
from omegaconf import OmegaConf

from VLABench.envs import load_env
from rlinf.envs.vlabench.venv import VLABenchSubprocEnv
from rlinf.envs.utils import (
    list_of_dict_to_dict_of_list,
    put_info_on_image,
    save_rollout_video,
    tile_images,
    to_tensor,
)


class VLABenchGymWrapper:
    """Converts VLABench's dm_control API to old-style gym 4-tuple.

    VLABench environments are based on dm_control's composer.Environment,
    which returns a TimeStep namedtuple from step(). This wrapper converts
    that API to the old gym convention: (obs, reward, done, info), where
    obs is the rich observation dict from get_observation().
    """

    def __init__(self, env):
        self._env = env

    def reset(self, **kwargs):
        """Reset the environment and return initial observation dict."""
        self._env.reset()
        obs = self._env.get_observation(require_pcd=False)
        return obs

    def step(self, action):
        """Step the environment and return (obs, reward, done, info)."""
        timestep = self._env.step(action)
        obs = self._env.get_observation(require_pcd=False)
        reward = float(timestep.reward) if timestep.reward is not None else 0.0
        done = bool(timestep.last())
        info = {}
        return obs, reward, done, info

    def close(self):
        """Close the environment."""
        pass

    def __getattr__(self, name):
        return getattr(self._env, name)


class VLABenchEnv(gym.Env):
    """RLinf environment wrapper for VLABench tasks.

    Manages a vectorized set of VLABench environments using subprocess isolation
    for parallel execution. Supports multi-task training by cycling through task
    names across environment instances.
    """

    def __init__(self, cfg, num_envs, seed, total_num_processes):
        self.cfg = cfg
        self.total_num_processes = total_num_processes
        self.num_envs = num_envs
        self.seed = seed
        self._is_start = True
        self.auto_reset = cfg.auto_reset
        self.ignore_terminations = cfg.get("ignore_terminations", False)
        self.group_size = self.cfg.group_size
        self.num_group = self.num_envs // self.group_size

        self.use_fixed_reset_state_ids = cfg.get("use_fixed_reset_state_ids", False)

        # Get task list from config
        # Convert OmegaConf ListConfig to standard Python list
        task_names_raw = OmegaConf.to_container(cfg.task_names, resolve=True)
        self.task_names = (
            task_names_raw if isinstance(task_names_raw, list) else [task_names_raw]
        )
        self.num_tasks = len(self.task_names)

        # Task and config mapping
        with open(
            os.path.join(os.getenv("VLABENCH_ROOT"), "configs/task_config.json"), "r"
        ) as f:
            self.task_configs = json.load(f)

        # Init envs and task descriptions
        self._init_reset_state_ids()
        self._init_envs()

        # Build task descriptions: one per env, cycling through task_names
        self.task_descriptions = [
            self.task_names[env_id % self.num_tasks]
            for env_id in range(self.num_envs)
        ]

        self.prev_step_reward = np.zeros(self.num_envs)
        self.use_rel_reward = cfg.use_rel_reward

        self._init_metrics()
        self._elapsed_steps = np.zeros(self.num_envs, dtype=np.int32)

        self.video_cfg = cfg.video_cfg
        self.video_cnt = 0
        self.render_images = []
        self.current_raw_obs = None

    def _init_envs(self):
        """Initialize VLABench environments using subprocess isolation."""
        self.task_ids = np.array(
            [env_id % self.num_tasks for env_id in range(self.num_envs)]
        )
        env_fns = self.get_env_fns()
        self.env = VLABenchSubprocEnv(env_fns)

    def _init_reset_state_ids(self):
        self.env_seeds = [self.seed + i for i in range(self.num_envs)]
        self.reset_state_ids = None

    def update_reset_state_ids(self):
        """No-op: VLABench uses random initialization per reset."""
        pass

    def get_env_fns(self):
        """Create environment factory functions for subprocess isolation."""
        env_fns = []

        for env_id in range(self.num_envs):
            task_name = self.task_names[env_id % self.num_tasks]
            seed = self.env_seeds[env_id]
            config = self.task_configs.get(task_name, None)
            random_init = self.cfg.get("random_init", True)

            def env_fn(task=task_name, s=seed, cfg=config, rand=random_init):
                np.random.seed(s)
                random.seed(s)
                env = load_env(task=task, config=cfg, random_init=rand)
                return VLABenchGymWrapper(env)

            env_fns.append(env_fn)

        return env_fns

    @property
    def elapsed_steps(self):
        """Current elapsed steps per environment."""
        return self._elapsed_steps

    @property
    def info_logging_keys(self):
        """Keys to log from episode info."""
        return []

    @property
    def is_start(self):
        """Whether this is the start of training."""
        return self._is_start

    @property
    def max_episode_steps(self):
        """Maximum episode steps per environment, from task config or cfg fallback."""
        steps = []
        for i in range(self.num_envs):
            task_name = self.task_names[i % self.num_tasks]
            config = self.task_configs.get(task_name, {})
            mel = config.get("evaluation", {}).get("max_episode_length", None)
            if mel is None:
                mel = self.cfg.max_episode_steps
            steps.append(mel)
        return np.array(steps, dtype=np.int32)

    @is_start.setter
    def is_start(self, value):
        self._is_start = value

    def _init_metrics(self):
        self.success_once = np.zeros(self.num_envs, dtype=bool)
        self.fail_once = np.zeros(self.num_envs, dtype=bool)
        self.progress_score = np.zeros(self.num_envs, dtype=np.float32)
        self.returns = np.zeros(self.num_envs)

    def _reset_metrics(self, env_idx=None):
        if env_idx is not None:
            mask = np.zeros(self.num_envs, dtype=bool)
            mask[env_idx] = True
            self.prev_step_reward[mask] = 0.0
            self.success_once[mask] = False
            self.fail_once[mask] = False
            self.progress_score[mask] = 0.0
            self.returns[mask] = 0.0
            self._elapsed_steps[env_idx] = 0
        else:
            self.prev_step_reward[:] = 0.0
            self.success_once[:] = False
            self.fail_once[:] = False
            self.progress_score[:] = 0.0
            self.returns[:] = 0.0
            self._elapsed_steps[:] = 0

    def _record_metrics(self, step_reward, terminations, infos):
        """Update running metrics and attach episode info to infos dict."""
        episode_info = {}
        self.returns += step_reward
        self.success_once = self.success_once | terminations
        episode_info["success_once"] = self.success_once.copy()
        episode_info["return"] = self.returns.copy()
        episode_info["episode_len"] = self.elapsed_steps.copy()
        episode_info["progress_score"] = self.progress_score.copy()
        episode_info["reward"] = episode_info["return"] / np.maximum(
            episode_info["episode_len"], 1
        )
        infos["episode"] = to_tensor(episode_info)
        return infos

    def _extract_image_and_state(self, obs):
        """Extract relevant fields from a single VLABench observation dict.

        Args:
            obs: Raw observation dict from VLABenchGymWrapper.step() containing
                'rgb' (multi-view images), 'q_state', and 'ee_state'.

        Returns:
            Dict with 'primary_image', 'wrist_image', 'joint_state', 'ee_state'.
        """
        ee = obs["ee_state"]
        ee_flat = np.concatenate(
            [np.asarray(ee["pos"]), np.asarray(ee["quat"])], axis=-1
        )
        return {
            "primary_image": obs["rgb"][0],
            "wrist_image": obs["rgb"][-1],
            "joint_state": obs["q_state"],
            "ee_state": ee_flat,
        }

    def _wrap_obs(self, obs_list):
        """Convert a list of raw VLABench obs dicts to batched tensor observations.

        Args:
            obs_list: List (or object array) of per-env observation dicts.

        Returns:
            Dict with batched tensors: primary_images, wrist_images,
            joint_states, ee_states, task_descriptions.
        """
        images_and_states_list = []
        for obs in obs_list:
            image_and_state = self._extract_image_and_state(obs)
            images_and_states_list.append(image_and_state)

        images_and_states = to_tensor(
            list_of_dict_to_dict_of_list(images_and_states_list)
        )

        primary_image_tensor = torch.stack(
            [value.clone() for value in images_and_states["primary_image"]]
        )
        wrist_image_tensor = torch.stack(
            [value.clone() for value in images_and_states["wrist_image"]]
        )

        joint_states = torch.stack(
            [value.clone() for value in images_and_states["joint_state"]]
        )
        ee_states = torch.stack(
            [value.clone() for value in images_and_states["ee_state"]]
        )

        return {
            "primary_images": primary_image_tensor,
            "wrist_images": wrist_image_tensor,
            "joint_states": joint_states,
            "ee_states": ee_states,
            "task_descriptions": self.task_descriptions,
        }

    def reset(
        self,
        env_idx: Optional[Union[int, list[int], np.ndarray]] = None,
        reset_state_ids=None,
    ):
        """Reset specified environments and return initial observations.

        Args:
            env_idx: Indices of environments to reset. If None, resets all.
            reset_state_ids: Unused for VLABench (random initialization).

        Returns:
            Tuple of (obs_dict, infos).
        """
        if env_idx is None:
            env_idx = np.arange(self.num_envs)

        if isinstance(env_idx, int):
            env_idx = [env_idx]

        raw_obs = self.env.reset(id=env_idx)

        obs = self._wrap_obs(raw_obs)
        self._reset_metrics(env_idx)
        infos = {}
        return obs, infos

    def step(self, actions=None, auto_reset=True):
        """Step all environments and return next observations.

        Args:
            actions: Actions to execute, shape [num_envs, action_dim].
            auto_reset: Whether to auto-reset done environments.

        Returns:
            Tuple of (obs, rewards, terminations, truncations, infos).
        """
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()

        self._elapsed_steps += 1
        raw_obs, _reward, terminations, info_lists = self.env.step(actions)
        self.current_raw_obs = raw_obs

        obs = self._wrap_obs(raw_obs)

        # info_lists is a numpy object array; convert to list of dicts
        infos = list_of_dict_to_dict_of_list(list(info_lists))
        truncations = self.elapsed_steps >= self.max_episode_steps

        step_reward = self._calc_step_reward(terminations)

        if self.video_cfg.save_video:
            plot_infos = {
                "rewards": step_reward,
                "terminations": terminations,
                "task": self.task_descriptions,
            }
            self.add_new_frames(raw_obs, plot_infos)

        infos = self._record_metrics(step_reward, terminations, infos)

        dones = terminations | truncations
        _auto_reset = auto_reset and self.auto_reset
        if dones.any() and _auto_reset:
            obs, infos = self._handle_auto_reset(dones, obs, infos)
        return (
            obs,
            to_tensor(step_reward),
            to_tensor(terminations),
            to_tensor(truncations),
            infos,
        )

    def chunk_step(self, chunk_actions):
        """Execute a sequence of actions across all environments.

        Args:
            chunk_actions: Actions of shape [num_envs, chunk_size, action_dim].

        Returns:
            Tuple of (obs, chunk_rewards, chunk_terminations, chunk_truncations, infos).
        """
        chunk_size = chunk_actions.shape[1]

        chunk_rewards = []
        raw_chunk_terminations = []
        raw_chunk_truncations = []

        for i in range(chunk_size):
            actions = chunk_actions[:, i]
            extracted_obs, step_reward, terminations, truncations, infos = self.step(
                actions, auto_reset=False
            )
            chunk_rewards.append(step_reward)
            raw_chunk_terminations.append(terminations)
            raw_chunk_truncations.append(truncations)

        chunk_rewards = torch.stack(chunk_rewards, dim=1)  # [num_envs, chunk_size]
        raw_chunk_terminations = torch.stack(
            raw_chunk_terminations, dim=1
        )  # [num_envs, chunk_size]
        raw_chunk_truncations = torch.stack(
            raw_chunk_truncations, dim=1
        )  # [num_envs, chunk_size]

        past_terminations = raw_chunk_terminations.any(dim=1)
        past_truncations = raw_chunk_truncations.any(dim=1)
        past_dones = torch.logical_or(past_terminations, past_truncations)

        if past_dones.any() and self.auto_reset:
            extracted_obs, infos = self._handle_auto_reset(
                past_dones.cpu().numpy(), extracted_obs, infos
            )

        if self.auto_reset or self.ignore_terminations:
            chunk_terminations = torch.zeros_like(raw_chunk_terminations)
            chunk_terminations[:, -1] = past_terminations

            chunk_truncations = torch.zeros_like(raw_chunk_truncations)
            chunk_truncations[:, -1] = past_truncations
        else:
            chunk_terminations = raw_chunk_terminations.clone()
            chunk_truncations = raw_chunk_truncations.clone()

        return (
            extracted_obs,
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            infos,
        )

    def _handle_auto_reset(self, dones, _final_obs, infos):
        """Reset done environments and store final observations in infos."""
        final_obs = copy.deepcopy(_final_obs)
        env_idx = np.arange(0, self.num_envs)[dones]
        final_info = copy.deepcopy(infos)
        if self.cfg.get("is_eval", False):
            self.update_reset_state_ids()
        obs, infos = self.reset(
            env_idx=env_idx,
            reset_state_ids=self.reset_state_ids[env_idx]
            if self.use_fixed_reset_state_ids and self.reset_state_ids is not None
            else None,
        )
        infos["final_observation"] = final_obs
        infos["final_info"] = final_info
        infos["_final_info"] = dones
        infos["_final_observation"] = dones
        infos["_elapsed_steps"] = dones
        return obs, infos

    def _calc_step_reward(self, terminations):
        """Compute step reward from termination signals.

        Args:
            terminations: Bool array of shape [num_envs].

        Returns:
            Float reward array of shape [num_envs].
        """
        reward = self.cfg.reward_coef * terminations
        reward_diff = reward - self.prev_step_reward
        self.prev_step_reward = reward

        if self.use_rel_reward:
            return reward_diff
        else:
            return reward

    def add_new_frames(self, raw_obs, plot_infos):
        """Render and record frames for video logging.

        Args:
            raw_obs: Object array of per-env observation dicts.
            plot_infos: Dict of scalar metrics to overlay on the image.
        """
        images = []
        for env_id, raw_single_obs in enumerate(raw_obs):
            info_item = {
                k: v if np.size(v) == 1 else v[env_id] for k, v in plot_infos.items()
            }
            # Use primary camera RGB (first view), flip vertically for display
            img = raw_single_obs["rgb"][0][::-1].copy()
            img = put_info_on_image(img, info_item)
            images.append(img)
        full_image = tile_images(images, nrows=int(np.sqrt(self.num_envs)))
        self.render_images.append(full_image)

    def flush_video(self, video_sub_dir: Optional[str] = None):
        """Save recorded frames to disk as a video.

        Args:
            video_sub_dir: Optional subdirectory under video_base_dir.
        """
        output_dir = os.path.join(self.video_cfg.video_base_dir, f"seed_{self.seed}")
        if video_sub_dir is not None:
            output_dir = os.path.join(output_dir, f"{video_sub_dir}")
        save_rollout_video(
            self.render_images,
            output_dir=output_dir,
            video_name=f"{self.video_cnt}",
        )
        self.video_cnt += 1
        self.render_images = []
