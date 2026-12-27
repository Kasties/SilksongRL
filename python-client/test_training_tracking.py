import json
from pathlib import Path
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
from PIL import Image

from training_tracking import TrainingTracker


class TrackingTests(unittest.TestCase):
    def test_episode_components_and_bounded_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = TrainingTracker({'tensorboard': False, 'directory': directory,
                'video': {'enabled': True, 'max_frames': 3, 'every_n_steps': 1}}, {'outcome_version': 2}, episode=7)
            for index in range(5):
                tracker.transition(2, index == 4,
                    {'visual': np.full((1, 8, 8), index / 5)}, {'boss_damage': 2}, 1)
            tracker.close()
            records = [json.loads(line) for line in (tracker.directory / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]['episode/index'], 8)
            self.assertEqual(records[0]['episode/return'], 10)
            self.assertEqual(records[0]['reward/unattributed'], 0)
            self.assertEqual(records[0]['episode/win_rate_100'], 1)
            with Image.open(tracker.directory / 'latest_episode.gif') as gif:
                self.assertEqual(gif.n_frames, 3)
                self.assertEqual(gif.size, (8, 8))

    def test_legacy_payload_and_partial_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = TrainingTracker({'tensorboard': False, 'directory': directory}, {})
            tracker.transition(-1, True, np.zeros(10))
            tracker.transition(100, False, np.zeros(10))
            tracker.close()
            records = [json.loads(line) for line in (tracker.directory / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertNotIn('episode/win', records[0])
            self.assertNotIn('reward/unattributed', records[0])
            self.assertFalse((tracker.directory / 'latest_episode.gif').exists())

    def test_tensorboard_failure_preserves_local_metrics(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch('torch.utils.tensorboard.SummaryWriter', side_effect=RuntimeError('test')), \
                warnings.catch_warnings(record=True):
            tracker = TrainingTracker({'directory': directory}, {})
            tracker.transition(1, True, np.zeros(10))
            tracker.close()
            self.assertIn('episode/return', (tracker.directory / 'metrics.jsonl').read_text())

    def test_tensorboard_receives_scalars_config_and_replay(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        with tempfile.TemporaryDirectory() as directory:
            tracker = TrainingTracker({'directory': directory, 'video': {'enabled': True, 'every_n_steps': 1}},
                                      {'outcome_version': 2, 'boss': 'Lace'}, episode=7)
            for index in range(3):
                tracker.transition(2, index == 2, {'visual': np.full((1, 8, 8), index / 3)}, {'boss_damage': 2}, 1)
            tracker.training(4, {'train/loss': 0.5})
            tracker.close()
            events = EventAccumulator(str(tracker.directory))
            events.Reload()
            episode = events.Scalars('episode/return')[0]
            self.assertEqual((episode.step, episode.value), (8, 6))
            self.assertEqual(events.Scalars('reward/boss_damage')[0].value, 6)
            loss = events.Scalars('train/loss')[0]
            self.assertEqual((loss.step, loss.value), (4, 0.5))
            replay = events.Images('video/latest_episode')[0]
            self.assertEqual((replay.width, replay.step), (8, 8))
            self.assertTrue(replay.encoded_image_string.startswith(b'GIF8'))
            self.assertIn('config/text_summary', events.Tags()['tensors'])

    def test_unverified_wins_are_not_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = TrainingTracker({'tensorboard': False, 'directory': directory}, {})
            tracker.transition(500, True, np.zeros(10), outcome=1)
            tracker.close()
            record = json.loads((tracker.directory / 'metrics.jsonl').read_text())
            self.assertNotIn('episode/win', record)
            self.assertNotIn('episode/win_rate_100', record)
            self.assertEqual(record['episode/outcome_reason'], 'legacy_unverified')

    def test_losses_and_interruptions_have_separate_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = TrainingTracker({'tensorboard': False, 'directory': directory}, {'outcome_version': 2})
            tracker.transition(-100, True, np.zeros(10), outcome=0, outcome_reason='hero_lethal_damage')
            tracker.transition(0, True, np.zeros(10), outcome=2, outcome_reason='savestate_reload')
            tracker.transition(500, True, np.zeros(10), outcome=1, outcome_reason='boss_zero_hp')
            tracker.close()
            records = [json.loads(line) for line in (tracker.directory / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(records[0]['episode/win_rate_100'], 0)
            self.assertNotIn('episode/win', records[1])
            self.assertEqual(records[1]['episode/interrupted'], 1)
            self.assertEqual(records[2]['episode/win_rate_100'], 0.5)
            self.assertEqual(records[2]['episode/known_outcomes_100'], 2)

    def test_rollout_boundary_does_not_complete_episode(self):
        from rl_core import DummyEnv
        from sb3_ppo_override import CustomPPO
        model = CustomPPO('MlpPolicy', DummyEnv(10, [2]), n_steps=2, batch_size=2,
                          n_epochs=1, save_freq=0, episode_rewards=[], device='cpu')
        self.addCleanup(model.logger.close)
        obs = np.zeros(10, dtype=np.float32)
        model.store_transition(obs, [0], 1, obs, False)
        model.store_transition(obs, [0], 2, obs, False)
        self.assertEqual(model.episodes_completed, 0)
        self.assertEqual(model.current_episode_reward, 3)
        model.store_transition(obs, [0], 4, obs, True)
        self.assertEqual(model.episodes_completed, 1)
        self.assertEqual(model.episode_rewards, [7])

    def test_terminal_rollout_disables_bootstrap(self):
        from rl_core import DummyEnv
        from sb3_ppo_override import CustomPPO
        model = CustomPPO('MlpPolicy', DummyEnv(10, [2]), n_steps=2, batch_size=2,
                          n_epochs=1, save_freq=0, episode_rewards=[], device='cpu')
        self.addCleanup(model.logger.close)
        obs = np.zeros(10, dtype=np.float32)
        with patch.object(model.rollout_buffer, 'compute_returns_and_advantage',
                          wraps=model.rollout_buffer.compute_returns_and_advantage) as compute:
            model.store_transition(obs, [0], 1, obs, False)
            model.store_transition(obs, [0], 2, obs, True)
            self.assertTrue(compute.call_args.kwargs['dones'][0])


if __name__ == '__main__':
    unittest.main()
