import asyncio
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import rl_core
from rl_core import DummyEnv
from sb3_ppo_override import CustomPPO
from parallel_training import ParallelCollector
from socket_server_parallel import EPISODE_START, STEP_HEADER, ParallelRLSocketServer
from training_tracking import TrainingTracker


def make_model():
    torch.set_num_threads(1)
    return CustomPPO('MlpPolicy', DummyEnv(10, [2, 3]), n_steps=2, batch_size=4,
        n_epochs=1, device='cpu', gamma=1, gae_lambda=1,
        policy_kwargs={'net_arch': [16]})


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.addCleanup(self.model.logger.close)
        self.obs = np.zeros(10, dtype=np.float32)

    def test_independent_returns_terminal_masks_and_rollout_barrier(self):
        for parameter in self.model.policy.parameters():
            torch.nn.init.zeros_(parameter)
        collector = ParallelCollector(self.model, num_envs=2, rollout_steps=4)
        collector.predict({0: self.obs, 1: self.obs})
        collector.store(0, self.obs, {'reward': 1, 'done': True})
        collector.store(1, self.obs, {'reward': 10, 'done': False})
        collector.predict({0: self.obs, 1: self.obs})
        collector.store(0, self.obs, {'reward': 2, 'done': False})
        with self.assertRaises(ValueError):
            collector.update()
        with self.assertRaises(ValueError):
            collector.predict({0: self.obs})
        collector.store(1, self.obs, {'reward': 20, 'done': True})
        captured = {}
        def train():
            captured['returns'] = self.model.rollout_buffer.returns.copy()
            captured['starts'] = self.model.rollout_buffer.episode_starts.copy()
        with patch.object(self.model, 'train', side_effect=train):
            collector.update()
        np.testing.assert_allclose(captured['returns'], [[1, 30], [2, 20]])
        np.testing.assert_array_equal(captured['starts'], [[True, True], [True, False]])
        np.testing.assert_array_equal(collector.episode_starts, [False, True])
        self.assertEqual(self.model.episode_rewards, [1, 30])
        self.assertEqual(self.model.episodes_completed, 2)
        self.assertEqual(self.model.num_timesteps, 4)

    def test_cached_action_statistics_and_real_update_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'checkpoint.zip'
            collector = ParallelCollector(self.model, 1, 2, checkpoint)
            collector.predict({0: self.obs})
            original = collector.pending[0]
            with patch.object(self.model.policy, 'get_distribution', side_effect=AssertionError('recomputed')):
                collector.store(0, self.obs, {'reward': 1, 'done': False}, 0.1)
            self.assertAlmostEqual(self.model.rollout_buffer.log_probs[0, 0], original.log_prob)
            self.assertAlmostEqual(self.model.rollout_buffer.values[0, 0], original.value)
            collector.predict({0: self.obs})
            collector.store(0, self.obs, {'reward': 3, 'done': False}, 0.1)
            before = [p.detach().clone() for p in self.model.policy.parameters()]
            metrics = collector.update()
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, self.model.policy.parameters())))
            self.assertGreater(metrics['train/transitions_per_second'], 0)
            self.assertTrue(checkpoint.exists())
            self.assertFalse(checkpoint.with_name('checkpoint.pending.zip').exists())
            resumed = CustomPPO.load(checkpoint, env=DummyEnv(10, [2, 3]), device='cpu')
            self.addCleanup(resumed.logger.close)
            self.assertEqual(resumed.times_trained, 1)
            self.assertEqual(self.model.episodes_completed, 0)
            self.assertEqual(collector.episode_returns[0], 4)

    def test_abandon_keeps_completed_fights_only(self):
        collector = ParallelCollector(self.model, num_envs=2, rollout_steps=10)
        def step(worker, reward, done=False):
            collector.predict({worker: self.obs})
            collector.store(worker, self.obs, {'reward': reward, 'done': done})
        step(0, 1); step(0, 2, True); step(0, 3); step(1, 9)
        collector.predict({0: self.obs})
        collector.abandon(0)
        self.assertEqual(collector.positions.tolist(), [2, 1])
        self.assertNotIn(0, collector.pending)
        collector.abandon(0)  # between fights there is nothing to drop
        self.assertEqual(collector.positions.tolist(), [2, 1])
        step(0, 5, True)
        self.assertEqual(self.model.rollout_buffer.episode_starts[:3, 0].tolist(), [1, 0, 1])
        self.assertEqual(self.model.episode_rewards, [3, 5])
        collector.abandon(1)  # a fight carried over from the start of the rollout
        self.assertEqual(collector.positions.tolist(), [3, 0])

    def test_update_runs_after_a_full_worker_abandons_between_fights(self):
        collector = ParallelCollector(self.model, num_envs=1, rollout_steps=2)
        for done in (False, True):
            collector.predict({0: self.obs})
            collector.store(0, self.obs, {'reward': 1, 'done': done})
        collector.abandon(0)
        self.assertTrue(collector.ready)
        collector.update()
        self.assertEqual(self.model.times_trained, 1)

    def test_parallel_telemetry_does_not_combine_fights(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = TrainingTracker({'tensorboard': False, 'directory': directory}, {'outcome_version': 2})
            tracker.transition(1, False, self.obs, env_id=0)
            tracker.transition(10, False, self.obs, env_id=1)
            tracker.transition(2, True, self.obs, outcome=1, env_id=0)
            tracker.transition(20, True, self.obs, outcome=0, env_id=1)
            tracker.close()
            records = [json.loads(line) for line in (tracker.directory / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([r['episode/return'] for r in records], [3, 30])
            self.assertEqual([r['episode/worker'] for r in records], [0, 1])
            self.assertEqual([r['episode/length'] for r in records], [2, 2])


class SocketTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = ParallelRLSocketServer(port=0, num_envs=2, rollout_steps=4)
        self.model = make_model()
        self.addCleanup(self.model.logger.close)
        rl_core.obs_dim, rl_core.obs_type = 10, 'vector'
        def initialize(payload):
            self.server.collector = ParallelCollector(self.model, 2, 4)
            return {'initialized': True, 'checkpoint_loaded': False}
        self.server.initialize = initialize
        self.server.dispatcher = asyncio.create_task(self.server.dispatch())
        self.server.server = await asyncio.start_server(self.server.handle_client, '127.0.0.1', 0)
        self.port = self.server.server.sockets[0].getsockname()[1]
        self.writers = []

    async def asyncTearDown(self):
        for writer in self.writers:
            writer.close()
            await writer.wait_closed()
        await self.server.close()

    async def connect(self, worker, **overrides):
        reader, writer = await asyncio.open_connection('127.0.0.1', self.port)
        self.writers.append(writer)
        payload = {'protocol_version': 4, 'worker_id': worker, 'boss_name': 'test',
            'observation_size': 10, 'action_space_shape': [2, 3], 'observation_type': 'vector',
            'step_interval': 0.1}
        payload.update(overrides)
        await self.server.send(writer, 0, payload)
        kind, response = await self.server.receive(reader)
        return reader, writer, kind, response

    async def send_step(self, writer, sequence, transition=None, state=None):
        # Byte for byte what SocketClient.EncodeStep writes.
        extra = json.dumps(transition).encode() if transition else b''
        data = (b'\x03' + STEP_HEADER.pack(sequence, 0 if transition else EPISODE_START, 0.1, len(extra)) + extra
                + np.zeros(10 if state is None else state, dtype='<f4').tobytes())
        writer.write(struct.pack('>I', len(data)) + data)
        await writer.drain()

    async def step(self, connection, sequence, reward=None, done=False):
        reader, writer = connection[:2]
        await self.send_step(writer, sequence, None if reward is None else {'reward': reward, 'done': done})
        kind, response = await asyncio.wait_for(self.server.receive(reader), 3)
        self.assertEqual(kind, 11, response)
        self.assertEqual(response['sequence'], sequence)
        return response

    async def test_two_games_reset_independently_then_update_together(self):
        a, b = await asyncio.gather(self.connect(0), self.connect(1))
        self.assertEqual(a[2], 10)
        await asyncio.gather(self.step(a, 0), self.step(b, 0))
        terminal = await self.step(a, 1, 1, True)
        self.assertIsNone(terminal['action'])
        await self.step(a, 2)  # reset observation, not a fake transition
        held = asyncio.create_task(self.step(a, 3, 2))
        await self.step(b, 1, 10)
        self.assertFalse(held.done())
        self.assertEqual(self.model.times_trained, 0)
        await self.step(b, 2, 20, True)
        self.assertIsNotNone((await held)['action'])
        self.assertEqual(self.model.times_trained, 1)
        self.assertEqual(self.model.episode_rewards, [1, 30])
        self.assertEqual(self.server.collector.positions.tolist(), [0, 0])

    async def test_duplicate_worker_and_mismatched_encounter_rejected(self):
        a = await self.connect(0)
        duplicate = await self.connect(0)
        wrong = await self.connect(1, boss_name='different')
        self.assertEqual(duplicate[2], 255)
        self.assertEqual(wrong[2], 255)
        self.assertIsNone(self.server.failure)
        self.assertTrue(a[3]['initialized'])

    async def reconnect(self, worker):
        # The old slot is released asynchronously, so retry as the mod does.
        for _ in range(100):
            connection = await self.connect(worker)
            if connection[2] == 10:
                return connection
            await asyncio.sleep(0.02)
        self.fail(connection[3])

    async def test_worker_reconnects_without_stopping_the_other(self):
        a, b = await asyncio.gather(self.connect(0), self.connect(1))
        await asyncio.gather(self.step(a, 0), self.step(b, 0))
        await self.step(a, 1, 100)
        a[1].close()
        await a[1].wait_closed()
        await self.step(b, 1, 10)
        a = await self.reconnect(0)
        held = asyncio.create_task(self.step(b, 2, 20, True))
        await self.step(a, 0)
        await self.step(a, 1, 1)
        self.assertEqual(self.model.times_trained, 0)
        await self.step(a, 2, 2, True)
        await held
        self.assertIsNone(self.server.failure)
        self.assertEqual(self.model.times_trained, 1)
        self.assertEqual(sorted(self.model.episode_rewards), [3, 30])

    async def test_worker_can_drop_while_held_at_the_rollout_barrier(self):
        a, b = await asyncio.gather(self.connect(0), self.connect(1))
        await asyncio.gather(self.step(a, 0), self.step(b, 0))
        await self.step(a, 1, 1)
        with patch('socket_server_parallel.HEARTBEAT_SECONDS', 0.05):
            await self.send_step(a[1], 2, {'reward': 2, 'done': False})
            await asyncio.sleep(0.2)
            a[1].close()
            await a[1].wait_closed()
            a = await self.reconnect(0)
        self.assertEqual(self.server.collector.positions.tolist(), [0, 0])
        self.assertEqual(self.server.waiting, {})
        await self.step(a, 0)
        await self.step(b, 1, 10)
        self.assertIsNone(self.server.failure)

    async def test_training_failure_still_stops_every_worker(self):
        a, b = await asyncio.gather(self.connect(0), self.connect(1))
        await asyncio.gather(self.step(a, 0), self.step(b, 0))
        with patch.object(self.server.collector, 'store', side_effect=RuntimeError('broken')):
            await self.send_step(a[1], 1, {'reward': 1, 'done': False})
            await asyncio.wait_for(b[0].read(), 3)
        self.assertEqual(self.server.failure, 'broken')

    async def test_malformed_step_only_drops_its_own_game(self):
        a, b = await asyncio.gather(self.connect(0), self.connect(1))
        a[1].write(struct.pack('>I', 5) + b'\x03bad!')
        self.assertEqual((await asyncio.wait_for(self.server.receive(a[0]), 3))[0], 255)
        await self.step(b, 0)
        self.assertIsNone(self.server.failure)

    def test_automatic_threads_only_for_screen_networks_on_the_processor(self):
        self.addCleanup(torch.set_num_threads, 1)
        server = ParallelRLSocketServer(num_envs=1, device='cpu')
        for kind, expected in (('hybrid', min(8, os.cpu_count())), ('vector', 1)):
            with patch.object(rl_core, 'initialize_model', side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    server.initialize({'observation_type': kind, 'observation_size': 1, 'boss_name': 'x', 'action_space_shape': [2]})
            self.assertEqual(torch.get_num_threads(), expected)


class ObservationTests(unittest.TestCase):
    """The screen-seeing encounters: frame stacks, what each network sees, and a real update."""

    def initialize(self, **overrides):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        previous = os.getcwd()
        os.chdir(directory.name)
        self.addCleanup(os.chdir, previous)
        self.settings = dict(obs_size=3 + 32 * 32 + 12, boss_name='Test Boss', action_space_shape=[3, 2],
            observation_type='hybrid', vector_obs_size=3, visual_w=32, visual_h=32, visual_f=4, device='cpu')
        self.settings.update(overrides)
        torch.set_num_threads(1)
        response = rl_core.initialize_model(**self.settings)
        self.addCleanup(rl_core.model.logger.close)
        return response

    def frame(self, value):
        size = self.settings['obs_size']
        return np.concatenate([np.full(3, 0.5), np.full(32 * 32, value), np.full(size - 3 - 32 * 32, 0.25)]).astype(np.float32)

    def test_frames_stack_per_game_and_restart_with_the_fight(self):
        self.initialize()
        self.assertEqual(rl_core.observe(0, self.frame(0.1), True)['visual'].shape, (4, 32, 32))
        rl_core.observe(1, self.frame(0.9), True)
        obs = rl_core.observe(0, self.frame(0.2), False)
        np.testing.assert_allclose(obs['visual'][:, 0, 0], [0.1, 0.1, 0.1, 0.2])
        self.assertEqual((len(obs['vector']), len(obs['state'])), (3, 12))
        obs = rl_core.observe(0, self.frame(0.3), True)
        np.testing.assert_allclose(obs['visual'][:, 0, 0], [0.3] * 4)
        rl_core.forget(1)
        np.testing.assert_allclose(rl_core.observe(1, self.frame(0.4), False)['visual'][:, 0, 0], [0.4] * 4)

    def test_actor_never_sees_the_critic_state(self):
        self.initialize()
        policy = rl_core.model.policy
        obs = rl_core.observe(0, self.frame(0.5), True)
        changed = dict(obs, state=obs['state'] + 0.5)
        a, b = (policy.obs_to_tensor({k: v[None] for k, v in o.items()})[0] for o in (obs, changed))
        with torch.no_grad():
            for x, y in zip(policy.get_distribution(a).distribution, policy.get_distribution(b).distribution):
                torch.testing.assert_close(x.logits, y.logits)
            self.assertNotEqual(policy.predict_values(a).item(), policy.predict_values(b).item())

    def check_update_and_resume(self, **overrides):
        self.assertFalse(self.initialize(**overrides)['checkpoint_loaded'])
        collector = ParallelCollector(rl_core.model, 2, 8, rl_core.checkpoint_path_for('Test Boss'))
        obs = {w: rl_core.observe(w, self.frame(0.1 * w), True) for w in (0, 1)}
        for update in range(2):  # the buffer has to be usable again after an update
            for row in range(4):
                collector.predict(obs)
                for w in (0, 1):
                    obs[w] = rl_core.observe(w, self.frame(0.1 * row), row == 0)
                    collector.store(w, obs[w], {'reward': row, 'done': row == 2})
            self.assertTrue(np.isfinite(collector.update()['train/value_loss']))
        weights = [p.detach().clone() for p in rl_core.model.policy.parameters()]
        self.assertTrue(rl_core.initialize_model(**self.settings)['checkpoint_loaded'])
        self.addCleanup(rl_core.model.logger.close)
        self.assertEqual(rl_core.model.times_trained, 2)
        for a, b in zip(weights, rl_core.model.policy.parameters()):
            torch.testing.assert_close(a, b)

    def test_split_critic_trains_and_resumes(self):
        self.check_update_and_resume()

    def test_screen_and_vector_without_critic_state_trains_and_resumes(self):
        self.check_update_and_resume(obs_size=3 + 32 * 32, visual_f=1)

    def test_checkpoint_for_other_observations_is_refused(self):
        self.initialize()
        with self.assertRaises(ValueError):
            rl_core.initialize_model(**dict(self.settings, visual_f=1))

    def test_checkpoint_copy_kept_every_thousand_fights(self):
        self.initialize()
        rl_core.model.episodes_completed = 1510
        collector = ParallelCollector(rl_core.model, 1, 2, rl_core.checkpoint_path_for('Test Boss'))
        for episodes in (1700, 2003, 2050):
            rl_core.model.episodes_completed = episodes
            collector.save_checkpoint()
        self.assertEqual(sorted(p.name for p in Path('models/test_boss').iterdir()), ['checkpoint.zip', 'checkpoint_2003.zip'])


if __name__ == '__main__':
    unittest.main()
