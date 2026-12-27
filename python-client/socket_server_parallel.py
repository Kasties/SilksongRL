"""Protocol v4: one observation/transition exchange per decision, many games.

Every message is JSON except a step, which is raw little-endian numbers: STEP_HEADER,
the transition the last action led to as JSON (may be empty), then the observation as float32.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import math
import struct

import numpy as np
import torch

import rl_core
from parallel_training import ParallelCollector
import training_tracking

PROTOCOL_VERSION = 4
STEP = 3
# Sequence number, flags, game seconds since the last step, transition length in bytes
STEP_HEADER = struct.Struct('<iBfi')
EPISODE_START = 1

HEARTBEAT_SECONDS = 5  # Must stay below the mod's 30 second read timeout.


class ParallelRLSocketServer:
    def __init__(self, host='localhost', port=8000, num_envs=1, rollout_steps=2048,
                 inference_batch_ms=1.0, torch_threads='auto', device='auto'):
        if not 1 <= num_envs <= 32 or rollout_steps < 2:
            raise ValueError('Expected 1-32 workers and at least two rollout steps')
        if not 0 <= inference_batch_ms <= 20 or (torch_threads != 'auto' and int(torch_threads) < 1):
            raise ValueError('Invalid inference batch delay or torch thread count')
        self.host, self.port = host, port
        self.num_envs, self.rollout_steps = num_envs, rollout_steps
        self.batch_delay = inference_batch_ms / 1000 if num_envs > 1 else 0
        self.device = device
        self.torch_threads = torch_threads
        torch.set_num_threads(1 if torch_threads == 'auto' else int(torch_threads))
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ppo')
        self.collector = None
        self.signature = None
        self.clients = {}
        self.queue = asyncio.Queue()
        self.waiting = {}
        self.failure = None
        self.init_lock = asyncio.Lock()
        self.dispatcher = None
        self.server = None
        self.eval_mode = False

    async def compute(self, function, *args):
        return await asyncio.get_running_loop().run_in_executor(self.executor, function, *args)

    async def start(self, on_listening=None):
        self.dispatcher = asyncio.create_task(self.dispatch())
        self.server = await asyncio.start_server(self.handle_client, self.host, self.port)
        print(f'[Parallel] Listening on {self.host}:{self.port}; {self.num_envs} worker(s), '
              f'{self.rollout_steps} target transitions/update', flush=True)
        if on_listening:
            on_listening()
        try:
            async with self.server:
                await self.server.serve_forever()
        finally:
            await self.close()

    async def close(self):
        if self.server:
            self.server.close()
            await self.server.wait_closed()
        for writer in list(self.clients.values()):
            writer.close()
        if self.dispatcher:
            self.dispatcher.cancel()
            await asyncio.gather(self.dispatcher, return_exceptions=True)
        # Complete an in-flight update before shutting down the executor.
        await self.compute(training_tracking.finish)
        self.executor.shutdown(wait=True)

    @staticmethod
    async def receive(reader):
        size = struct.unpack('>I', await reader.readexactly(4))[0]
        if not 1 <= size <= 4 * 1024 * 1024:
            raise ValueError('Invalid message size')
        data = await reader.readexactly(size)
        if data[0] == STEP:
            return STEP, ParallelRLSocketServer.parse_step(data)
        payload = json.loads(data[1:])
        if not isinstance(payload, dict):
            raise ValueError('Expected a JSON object')
        return data[0], payload

    @staticmethod
    def parse_step(data):
        start = 1 + STEP_HEADER.size
        if len(data) < start:
            raise ValueError('Truncated step')
        sequence, flags, game_seconds, length = STEP_HEADER.unpack_from(data, 1)
        if length < 0 or start + length > len(data) or (len(data) - start - length) % 4:
            raise ValueError('Malformed step')
        return {'sequence': sequence, 'episode_start': bool(flags & EPISODE_START), 'game_seconds': game_seconds,
                'transition': json.loads(data[start:start + length]) if length else None,
                'state': np.frombuffer(data, dtype='<f4', offset=start + length)}

    @staticmethod
    async def send(writer, kind, payload):
        data = bytes([kind]) + json.dumps(payload, allow_nan=False, separators=(',', ':')).encode()
        writer.write(struct.pack('>I', len(data)) + data)
        await writer.drain()

    def initialize(self, payload):
        if self.torch_threads == 'auto':
            # Extra threads only help the screen network, and only when no GPU runs it.
            on_gpu = self.device != 'cpu' and torch.cuda.is_available()
            screen = payload.get('observation_type', 'vector') != 'vector'
            torch.set_num_threads(min(8, os.cpu_count() or 1) if screen and not on_gpu else 1)
        response = rl_core.initialize_model(payload['observation_size'], payload['boss_name'],
            payload['action_space_shape'], payload.get('observation_type', 'vector'),
            payload.get('vector_obs_size'), payload.get('visual_width', 0),
            payload.get('visual_height', 0), payload.get('visual_frames', 0), device=self.device)
        self.collector = ParallelCollector(rl_core.model, self.num_envs, self.rollout_steps,
            rl_core.checkpoint_path_for(payload['boss_name']))
        model = self.collector.model
        name = torch.cuda.get_device_name(model.device) if model.device.type == 'cuda' else 'processor'
        print(f'[Parallel] Running the network on: {name} ({torch.get_num_threads()} thread(s))')
        metadata = {key: value for key, value in payload.items() if key != 'worker_id'}
        metadata.update({'boss': payload['boss_name'], 'num_envs': self.num_envs,
            'checkpoint_loaded': response['checkpoint_loaded'],
            'ppo': {key: getattr(model, key) for key in (
                'n_steps', 'batch_size', 'n_epochs', 'gamma', 'gae_lambda', 'ent_coef', 'vf_coef', 'max_grad_norm')},
            'learning_rate': float(model.lr_schedule(1)), 'clip_range': float(model.clip_range(1)),
            'device': str(model.device), 'rollout_transitions': model.n_steps * self.num_envs})
        training_tracking.start(metadata, model.episodes_completed)
        return response

    async def register(self, payload, writer):
        if payload.get('protocol_version') != PROTOCOL_VERSION:
            raise ValueError(f'This trainer requires mod protocol v{PROTOCOL_VERSION}. Rebuild and install the mod.')
        worker = int(payload.get('worker_id', 0))
        if not 0 <= worker < self.num_envs:
            raise ValueError(f'Worker ID must be between 0 and {self.num_envs - 1}')
        keys = ('boss_name', 'observation_size', 'action_space_shape', 'observation_type',
                'vector_obs_size', 'visual_width', 'visual_height', 'visual_frames', 'reward_parameters',
                'step_interval', 'outcome_version', 'eval_mode')
        signature = {key: payload.get(key) for key in keys}
        async with self.init_lock:
            if self.failure:
                raise ValueError(self.failure)
            if worker in self.clients:
                raise ValueError(f'Worker {worker} is already connected')
            if self.signature is not None and signature != self.signature:
                raise ValueError('All workers must use the same encounter, observations, timestep and mode')
            if self.collector is None:
                response = await self.compute(self.initialize, payload)
                self.signature = signature
                self.eval_mode = bool(payload.get('eval_mode', False))
            else:
                response = {'initialized': True, 'checkpoint_loaded': True,
                    'boss_name': payload['boss_name'], 'observation_size': payload['observation_size']}
            self.clients[worker] = writer
            response.update({'protocol_version': PROTOCOL_VERSION, 'worker_id': worker, 'num_envs': self.num_envs})
            print(f'[Parallel] Worker {worker} connected ({len(self.clients)}/{self.num_envs})', flush=True)
            return worker, response

    async def handle_client(self, reader, writer):
        worker = None
        future = None
        sequence = 0
        try:
            kind, payload = await self.receive(reader)
            if kind != 0:
                raise ValueError('Initialize must be the first message')
            worker, response = await self.register(payload, writer)
            await self.send(writer, 10, response)
            while True:
                kind, payload = await self.receive(reader)
                if kind != STEP or payload.get('sequence') != sequence:
                    raise ValueError('Expected STEP with the next sequence number')
                if self.failure:
                    raise ValueError(self.failure)
                future = asyncio.get_running_loop().create_future()
                await self.queue.put((worker, payload, future))
                while not future.done():
                    await asyncio.wait([future], timeout=HEARTBEAT_SECONDS)
                    if not future.done():
                        if reader.at_eof():
                            raise ConnectionError('Worker disconnected while waiting')
                        await self.send(writer, 13, {'waiting': 'rollout_or_update'})
                response = future.result()
                response['sequence'] = sequence
                await self.send(writer, 11, response)
                sequence += 1
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        except Exception as exc:
            try:
                await self.send(writer, 255, {'error': str(exc)})
            except (ConnectionError, OSError):
                pass
            print(f'[Parallel] Worker {worker}: {exc}', flush=True)
        finally:
            if future and not future.done():
                future.cancel()
            if worker is not None:
                await self.release(worker)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    async def release(self, worker):
        """Free a worker's slot so its game can reconnect; the others keep going."""
        try:
            if not self.failure:
                # On the compute thread, so it cannot overlap a batch or an update.
                await self.compute(self.abandon, worker)
                print(f'[Parallel] Worker {worker} disconnected; its unfinished fight was dropped. '
                      'Waiting for it to reconnect.', flush=True)
        except Exception as exc:
            self.fail(f'Could not release worker {worker}: {exc}')
        finally:
            self.clients.pop(worker, None)

    def abandon(self, worker):
        self.waiting.pop(worker, None)
        self.collector.abandon(worker)
        rl_core.forget(worker)

    def fail(self, reason):
        if self.failure:
            return
        self.failure = reason
        print(f'[Parallel] Session stopped: {reason}', flush=True)
        for writer in self.clients.values():
            writer.close()

    def process_requests(self, batch):
        for worker, payload, future in batch:
            if self.failure:
                raise RuntimeError(self.failure)
            if future.cancelled():
                continue  # The worker disconnected before this batch started.
            if worker in self.waiting:
                raise ValueError('Duplicate outstanding worker request')
            state = payload['state']
            if state.shape != (rl_core.obs_dim,) or not np.isfinite(state).all():
                raise ValueError('Observation has the wrong shape or non-finite values')
            observation = rl_core.observe(worker, state, payload['episode_start'])
            transition = payload.get('transition')
            game_seconds = payload['game_seconds']
            if not math.isfinite(game_seconds) or game_seconds < 0:
                raise ValueError('Invalid simulated duration')
            if self.eval_mode:
                if transition is not None:
                    raise ValueError('Evaluation must not send transitions')
            elif transition is not None:
                self.collector.store(worker, observation, transition, game_seconds)
            elif worker in self.collector.pending or not self.collector.episode_starts[worker]:
                raise ValueError('Missing transition for the previous action')
            self.waiting[worker] = ((observation, bool(transition and transition['done'])), future)
        if not self.eval_mode and self.collector.ready:
            self.collector.update()
        requests = {worker: observation for worker, ((observation, done), _) in self.waiting.items()
                    if not done and (self.eval_mode or not self.collector.full(worker))}
        actions = self.collector.predict(requests, not self.eval_mode) if requests else {}
        responses = []
        for worker, ((_, done), future) in list(self.waiting.items()):
            if self.eval_mode or not self.collector.full(worker):
                responses.append((future, {'action': None if done else actions[worker], 'stored': True}))
                del self.waiting[worker]
        return responses

    async def dispatch(self):
        while True:
            batch = [await self.queue.get()]
            if self.batch_delay:
                await asyncio.sleep(self.batch_delay)
            while not self.queue.empty():
                batch.append(self.queue.get_nowait())
            try:
                responses = await self.compute(self.process_requests, batch)
                if self.failure:
                    for future, _ in responses:
                        if not future.done():
                            future.set_exception(RuntimeError(self.failure))
                    raise RuntimeError(self.failure)
                for future, response in responses:
                    if not future.done():
                        future.set_result(response)
            except Exception as exc:
                self.fail(str(exc))
                for _, future in self.waiting.values():
                    if not future.done():
                        future.set_exception(RuntimeError(str(exc)))
                self.waiting.clear()
                for _, _, future in batch:
                    if not future.done():
                        future.set_exception(RuntimeError(str(exc)))
