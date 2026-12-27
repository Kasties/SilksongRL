"""Local TensorBoard telemetry. Video encoding and disk logging run off the game loop."""
import atexit
from dataclasses import dataclass, field
from collections import defaultdict, deque
import json
from pathlib import Path
from queue import Queue, Full
from threading import Thread, BoundedSemaphore
import time
import warnings

import numpy as np


@dataclass
class EpisodeMetrics:
    total: float = 0.0
    length: int = 0
    components: object = field(default_factory=lambda: defaultdict(float))
    frames: object = None
    started: float = field(default_factory=time.monotonic)


class TrainingTracker:
    def __init__(self, settings, metadata, episode=0):
        self.settings = settings
        self.episode = episode
        self.steps = 0
        self.environments = {}
        self.returns = deque(maxlen=100)
        self.outcomes = deque(maxlen=100)
        self.video = settings.get('video', {})
        self.stride = max(1, int(self.video.get('every_n_steps', 4)))
        self.max_frames = max(2, int(self.video.get('max_frames', 600)))
        self.closed = False
        self.queue = Queue(maxsize=256)
        self.video_slot = BoundedSemaphore(1)
        self.directory = Path(settings.get('directory', 'logs/training')) / (time.strftime('%Y%m%d-%H%M%S') + '-' + str(time.time_ns()))
        self.directory.mkdir(parents=True, exist_ok=True)
        print(f'[Tracking] Local metrics and replays: {self.directory.resolve()}')
        self.metadata = metadata
        (self.directory / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        self.worker = Thread(target=self._work, daemon=True, name='training-tracking')
        self.worker.start()
        atexit.register(self.close)

    def _open_writer(self):
        """TensorBoard is optional: metrics.jsonl keeps recording without it."""
        if not self.settings.get('tensorboard', True):
            return None
        writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=str(self.directory), flush_secs=10)
            writer.add_text('config', '```json\n' + json.dumps(self.metadata, indent=2) + '\n```')
            print(f'[Tracking] TensorBoard: tensorboard --logdir "{self.directory.parent.resolve()}"')
            return writer
        except Exception as exc:
            if writer:
                writer.close()
            warnings.warn(f'TensorBoard unavailable; local telemetry continues: {exc}')
            return None

    @staticmethod
    def _write_scalars(writer, metrics):
        # Fights and PPO updates advance separately, so each has its own x-axis.
        step = metrics['train/update'] if 'train/update' in metrics else metrics['episode/index']
        for key, value in metrics.items():
            if key not in ('train/update', 'episode/index') and isinstance(value, (int, float)):
                writer.add_scalar(key, value, step)
        if 'episode/outcome_reason' in metrics:
            writer.add_text('episode/outcome_reason', metrics['episode/outcome_reason'], step)

    @staticmethod
    def _write_replay(writer, path, size, step):
        # add_video() needs moviepy and re-encodes; TensorBoard plays GIF bytes as they are.
        from tensorboard.compat.proto.summary_pb2 import Summary
        image = Summary.Image(width=size[0], height=size[1], colorspace=1,
                              encoded_image_string=path.read_bytes())
        writer.file_writer.add_summary(Summary(value=[Summary.Value(tag='video/latest_episode', image=image)]), step)

    def _work(self):
        writer = self._open_writer()
        try:
            with (self.directory / 'metrics.jsonl').open('a', encoding='utf-8') as output:
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    metrics, frames = item
                    try:
                        output.write(json.dumps(metrics) + '\n')
                        output.flush()
                        if writer:
                            self._write_scalars(writer, metrics)
                        if frames:
                            from PIL import Image
                            images = [Image.fromarray(frame) for frame in frames]
                            path = self.directory / 'latest_episode.gif'
                            temporary = path.with_suffix('.tmp.gif')
                            images[0].save(temporary, save_all=True, append_images=images[1:],
                                           duration=round(1000 / max(1, int(self.video.get('fps', 8)))), loop=0)
                            temporary.replace(path)
                            if writer:
                                self._write_replay(writer, path, images[0].size, metrics['episode/index'])
                    except Exception as exc:
                        warnings.warn(f'Telemetry item failed; training continues: {exc}')
                    finally:
                        if frames:
                            self.video_slot.release()
        finally:
            if writer:
                try:
                    writer.close()
                except Exception as exc:
                    warnings.warn(f'TensorBoard close failed: {exc}')

    def _enqueue(self, metrics, frames=None):
        if self.closed:
            return
        try:
            # Keep at most one queued replay, even if logging is temporarily slow.
            if frames and not self.video_slot.acquire(blocking=False):
                frames = None
            self.queue.put_nowait((metrics, frames))
        except Full:
            if frames:
                self.video_slot.release()
            warnings.warn('Telemetry queue full; dropping this item to avoid blocking training')

    def transition(self, reward, done, obs, components=None, outcome=None, outcome_reason="unknown", env_id=0):
        if env_id not in self.environments:
            self.environments[env_id] = EpisodeMetrics(frames=deque(maxlen=self.max_frames))
        episode = self.environments[env_id]
        self.steps += 1
        episode.length += 1
        episode.total += float(reward)
        for key, value in (components or {}).items():
            episode.components[key] += float(value)
        if self.video.get('enabled', False) and isinstance(obs, dict) and 'visual' in obs:
            if (episode.length - 1) % self.stride == 0 or done:
                # Unity's image rows run from the bottom up
                episode.frames.append((np.clip(obs['visual'][-1][::-1], 0, 1) * 255).astype(np.uint8))
        if not done:
            return
        self.episode += 1
        self.returns.append(episode.total)
        metrics = {'episode/index': self.episode, 'episode/worker': env_id, 'episode/return': episode.total,
                   'episode/return_mean_100': float(np.mean(self.returns)),
                   'episode/length': episode.length, 'episode/seconds': time.monotonic() - episode.started,
                   'session/transitions': self.steps}
        trusted = self.metadata.get('outcome_version', 0) >= 2
        known = trusted and outcome in (0, 1)
        self.outcomes.append(int(outcome == 1) if known else None)
        metrics['episode/outcome_known'] = int(known)
        metrics['episode/outcome_reason'] = outcome_reason if trusted else 'legacy_unverified'
        metrics['episode/interrupted'] = int(trusted and outcome == 2)
        resolved = [value for value in self.outcomes if value is not None]
        metrics['episode/known_outcomes_100'] = len(resolved)
        if known:
            metrics['episode/win'] = int(outcome == 1)
        if resolved:
            metrics['episode/win_rate_100'] = float(np.mean(resolved))
        vector = obs.get('state', obs.get('vector')) if isinstance(obs, dict) else obs
        if vector is not None and len(vector) >= 10:
            metrics['episode/final_hero_hp_fraction'] = float(vector[4])
            metrics['episode/final_boss_hp_fraction'] = float(vector[9])
        metrics.update({f'reward/{key}': value for key, value in episode.components.items()})
        if episode.components:
            metrics['reward/unattributed'] = episode.total - sum(episode.components.values())
        self._enqueue(metrics, list(episode.frames))
        episode.total = 0.0
        episode.length = 0
        episode.components.clear()
        episode.frames.clear()
        episode.started = time.monotonic()

    def discard(self, env_id):
        """Forget a worker's unfinished fight after it disconnects."""
        self.environments.pop(env_id, None)

    def training(self, update, values):
        metrics = {key: float(value) for key, value in values.items()
                   if key.startswith('train/') and isinstance(value, (int, float, np.number))}
        metrics['train/update'] = update
        self._enqueue(metrics)

    def close(self):
        if not self.closed:
            self.closed = True
            deadline = time.monotonic() + 30
            while self.worker.is_alive():
                try:
                    self.queue.put(None, timeout=0.1)
                    break
                except Full:
                    if time.monotonic() >= deadline:
                        break
            self.worker.join(timeout=max(0, deadline - time.monotonic()))
            if self.worker.is_alive():
                warnings.warn('Tracking shutdown timed out; some pending telemetry may not be flushed')
            atexit.unregister(self.close)


tracker = None
settings = {}


def configure(config):
    global settings
    settings = config or {}


def finish():
    global tracker
    if tracker:
        tracker.close()
        tracker = None


def start(metadata, episode=0):
    global tracker
    finish()
    if settings.get('enabled', False):
        try:
            tracker = TrainingTracker(settings, metadata, episode)
        except Exception as exc:
            warnings.warn(f'Tracking could not start: {exc}')
