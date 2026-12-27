"""Shared, on-policy PPO collector. Each worker owns one column of the rollout.

The network stays frozen until every worker has filled its column. Inference
returns actions, values and log probabilities in a single forward pass. No
Unity state is advanced while a worker waits at the rollout barrier.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer

from sb3_ppo_override import DeviceDictRolloutBuffer
import training_tracking

# A copy of the checkpoint is kept each time this many more fights are done
KEEP_EVERY = 1000


def stack_observations(observations):
    if isinstance(observations[0], dict):
        return {key: np.stack([obs[key] for obs in observations]) for key in observations[0]}
    return np.stack(observations)


@dataclass
class PendingAction:
    observation: object
    action: np.ndarray
    value: float
    log_prob: float


class ParallelCollector:
    def __init__(self, model, num_envs=1, rollout_steps=2048, checkpoint_path=None):
        if num_envs < 1 or rollout_steps < 2:
            raise ValueError('num_envs must be positive and rollout_steps must be at least 2')
        self.model = model
        self.num_envs = num_envs
        # Preserve the total update size as workers are added (rounded upward).
        self.steps_per_env = max(2, (rollout_steps + num_envs - 1) // num_envs)
        model.n_envs = num_envs
        model.n_steps = self.steps_per_env
        model.batch_size = min(model.batch_size, self.steps_per_env * num_envs)
        buffer_type = DeviceDictRolloutBuffer if hasattr(model.observation_space, 'spaces') else RolloutBuffer
        model.rollout_buffer = buffer_type(self.steps_per_env, model.observation_space,
            model.action_space, device=model.device, gamma=model.gamma,
            gae_lambda=model.gae_lambda, n_envs=num_envs)
        self.positions = np.zeros(num_envs, dtype=np.int64)
        self.episode_starts = np.ones(num_envs, dtype=bool)
        self.episode_returns = np.zeros(num_envs, dtype=np.float64)
        self.pending = {}
        self.last_observations = {}
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.kept = model.episodes_completed // KEEP_EVERY
        self.started = time.monotonic()
        self.transitions = 0
        self.simulated_seconds = 0.0
        self.inference_seconds = 0.0
        self.inference_batches = 0
        self.inference_items = 0
        self.max_step_seconds = 0.0

    def predict(self, requests, training=True):
        """requests maps a worker index to its current observation."""
        ids = list(requests)
        if training and any(worker in self.pending or self.full(worker) for worker in ids):
            raise ValueError('Worker already has an action or is waiting for an update')
        started = time.monotonic()
        self.model.policy.set_training_mode(False)
        # On a GPU each worker replays the captured network instead.
        replayed = [self.model.act_on_graph(obs) for obs in requests.values()]
        if None not in replayed:
            actions, values, log_probs = zip(*replayed)
        else:
            obs_tensor, _ = self.model.policy.obs_to_tensor(stack_observations(list(requests.values())))
            with torch.no_grad():
                actions, values, log_probs = self.model.policy(obs_tensor, deterministic=False)
            actions = actions.cpu().numpy()
            values = values.cpu().numpy().reshape(-1)
            log_probs = log_probs.cpu().numpy().reshape(-1)
        self.inference_seconds += time.monotonic() - started
        self.inference_batches += 1
        self.inference_items += len(ids)
        result = {}
        for index, worker in enumerate(ids):
            if training:
                self.pending[worker] = PendingAction(requests[worker], actions[index].copy(),
                    float(values[index]), float(log_probs[index]))
            result[worker] = actions[index].tolist()
        return result

    def store(self, worker, observation, transition, game_seconds=0.0):
        if worker not in self.pending or self.full(worker):
            raise ValueError('Transition has no matching action')
        reward = float(transition['reward'])
        done = transition['done']
        if not np.isfinite(reward) or not isinstance(done, bool):
            raise ValueError('Invalid reward or done flag')
        previous = self.pending.pop(worker)
        row = int(self.positions[worker])
        buffer = self.model.rollout_buffer
        if isinstance(previous.observation, dict):
            for key, value in previous.observation.items():
                buffer.observations[key][row, worker] = value
        else:
            buffer.observations[row, worker] = previous.observation
        buffer.actions[row, worker] = previous.action
        buffer.rewards[row, worker] = reward
        buffer.episode_starts[row, worker] = self.episode_starts[worker]
        buffer.values[row, worker] = previous.value
        buffer.log_probs[row, worker] = previous.log_prob
        self.positions[worker] += 1
        self.episode_starts[worker] = done
        self.last_observations[worker] = observation
        self.model.num_timesteps += 1
        self.transitions += 1
        self.simulated_seconds += max(0, game_seconds)
        self.max_step_seconds = max(self.max_step_seconds, game_seconds)
        self.episode_returns[worker] += reward
        if done:
            self.model.episodes_completed += 1
            self.model.episode_rewards.append(float(self.episode_returns[worker]))
            self.episode_returns[worker] = 0
        if training_tracking.tracker:
            training_tracking.tracker.transition(reward, done, observation,
                transition.get('reward_components'), transition.get('outcome'),
                transition.get('outcome_reason', 'unknown'), env_id=worker)

    def abandon(self, worker):
        """Drop a disconnected worker's unfinished fight, keeping its completed ones.

        The remaining rows end on a terminal transition, so a fight that was cut
        off is neither trained as a death nor joined to the next one.
        """
        self.pending.pop(worker, None)
        row = int(self.positions[worker])
        if not self.episode_starts[worker]:
            starts = np.flatnonzero(self.model.rollout_buffer.episode_starts[:row, worker])
            row = int(starts[-1]) if len(starts) else 0
        self.positions[worker] = row
        self.episode_starts[worker] = True
        self.episode_returns[worker] = 0
        if training_tracking.tracker:
            training_tracking.tracker.discard(worker)

    def full(self, worker):
        return self.positions[worker] >= self.steps_per_env

    @property
    def ready(self):
        return bool(np.all(self.positions == self.steps_per_env))

    def update(self):
        if not self.ready or self.pending:
            raise ValueError('All workers must finish their rollout before PPO updates')
        buffer = self.model.rollout_buffer
        obs_tensor, _ = self.model.policy.obs_to_tensor(stack_observations(
            [self.last_observations[worker] for worker in range(self.num_envs)]))
        with torch.no_grad():
            last_values = self.model.policy.predict_values(obs_tensor)
        buffer.pos = buffer.buffer_size
        buffer.full = True
        buffer.compute_returns_and_advantage(last_values, self.episode_starts.copy())
        started = time.monotonic()
        self.model.train()
        elapsed = time.monotonic() - started
        self.model.times_trained += 1
        self.model.policy.set_training_mode(False)
        buffer.reset()
        self.positions.fill(0)
        self.save_checkpoint()
        wall_seconds = max(1e-6, time.monotonic() - self.started)
        metrics = dict(self.model.logger.name_to_value)
        metrics.update({
            'train/update_seconds': elapsed,
            'train/transitions_per_second': self.transitions / wall_seconds,
            'train/aggregate_game_speed': self.simulated_seconds / wall_seconds,
            'train/max_step_game_seconds': self.max_step_seconds,
            'train/inference_ms_per_batch': 1000 * self.inference_seconds / max(1, self.inference_batches),
            'train/mean_inference_batch': self.inference_items / max(1, self.inference_batches),
            'train/num_envs': self.num_envs,
            'train/rollout_transitions': self.steps_per_env * self.num_envs,
        })
        print(f'[Parallel] Update {self.model.times_trained}: '
              f'{metrics["train/transitions_per_second"]:.1f} transitions/s, '
              f'{metrics["train/aggregate_game_speed"]:.2f}x aggregate game speed, '
              f'PPO {elapsed:.2f}s', flush=True)
        if training_tracking.tracker:
            training_tracking.tracker.training(self.model.times_trained, metrics)
        return metrics

    def save_checkpoint(self):
        if self.checkpoint_path:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.checkpoint_path.with_name(self.checkpoint_path.stem + '.pending.zip')
            self.model.save(str(temporary))
            os.replace(temporary, self.checkpoint_path)
            episodes = self.model.episodes_completed
            if episodes // KEEP_EVERY > self.kept:
                self.kept = episodes // KEEP_EVERY
                shutil.copyfile(self.checkpoint_path,
                    self.checkpoint_path.with_name(f'{self.checkpoint_path.stem}_{episodes}.zip'))
