from typing import List, Any, Optional, Tuple

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import DictRolloutBuffer
from stable_baselines3.common.distributions import MultiCategoricalDistribution
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.type_aliases import DictRolloutBufferSamples


class DeviceDictRolloutBuffer(DictRolloutBuffer):
    """
    Moves the whole rollout to the policy's device once and slices minibatches there. SB3 gathers
    every minibatch in RAM and copies it over, which was nearly all of an update's time.
    """

    FIELDS = ("actions", "values", "log_probs", "advantages", "returns")

    def get(self, batch_size: Optional[int] = None):
        if not self.generator_ready:
            # Flattened as SB3 does. The observations move over for good. The rest stay arrays as
            # well, since train() reads values and returns once it is done.
            self.observations = {key: torch.as_tensor(self.swap_and_flatten(obs), device=self.device)
                                 for key, obs in self.observations.items()}
            for name in self.FIELDS:
                setattr(self, name, self.swap_and_flatten(getattr(self, name)))
            # Actions cast to float32, as SB3 does per minibatch
            self.on_device = {name: torch.as_tensor(getattr(self, name).astype(np.float32, copy=False), device=self.device)
                              for name in self.FIELDS}
            self.generator_ready = True
        yield from super().get(batch_size)

    def _get_samples(self, batch_inds: np.ndarray, env: Any = None) -> DictRolloutBufferSamples:
        batch_inds = torch.as_tensor(batch_inds, device=self.device)
        fields = self.on_device
        return DictRolloutBufferSamples(
            observations={key: obs[batch_inds] for key, obs in self.observations.items()},
            actions=fields["actions"][batch_inds],
            old_values=fields["values"][batch_inds].flatten(),
            old_log_prob=fields["log_probs"][batch_inds].flatten(),
            advantages=fields["advantages"][batch_inds].flatten(),
            returns=fields["returns"][batch_inds].flatten(),
        )


class _CudaActGraph:
    """
    Captures the policy's batch-1 forward pass (features -> action_logits, value) into a single
    CUDA Graph so act() submits one GPU graph replay instead of dozens of small kernels.
    Action sampling runs on CPU from the tiny logits vector. Because Adam updates policy weights
    in-place, the captured graph stays valid across PPO updates without recapture.
    """

    def __init__(self, policy: Any, sample_obs: Any) -> None:
        self.policy = policy
        self.is_dict = isinstance(sample_obs, dict)
        device = policy.device

        if self.is_dict:
            self.cpu_obs = {
                k: torch.empty((1,) + np.asarray(v).shape, dtype=torch.float32, pin_memory=True)
                for k, v in sample_obs.items()
            }
            self.static_obs: Any = {
                k: torch.empty_like(t, device=device) for k, t in self.cpu_obs.items()
            }
        else:
            arr = np.asarray(sample_obs, dtype=np.float32)
            self.cpu_obs = torch.empty((1,) + arr.shape, dtype=torch.float32, pin_memory=True)
            self.static_obs = torch.empty_like(self.cpu_obs, device=device)

        policy.set_training_mode(False)
        self._copy_in(sample_obs)

        # Warm up on a side stream so cuDNN/cuBLAS initialize workspaces outside capture
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                self._forward()
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.static_logits, self.static_value = self._forward()

    def _copy_in(self, obs: Any) -> None:
        if self.is_dict:
            for k, v in obs.items():
                self.cpu_obs[k].copy_(torch.as_tensor(v, dtype=torch.float32).unsqueeze(0))
                self.static_obs[k].copy_(self.cpu_obs[k], non_blocking=True)
        else:
            self.cpu_obs.copy_(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            self.static_obs.copy_(self.cpu_obs, non_blocking=True)

    def _forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.policy.extract_features(self.static_obs)
        if self.policy.share_features_extractor:
            latent_pi, latent_vf = self.policy.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.policy.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.policy.mlp_extractor.forward_critic(vf_features)
        return self.policy.action_net(latent_pi), self.policy.value_net(latent_vf)

    def act(self, obs: Any) -> Tuple[np.ndarray, float, float]:
        with torch.no_grad():
            self._copy_in(obs)
            self.graph.replay()
            logits = self.static_logits.cpu()
            value = self.static_value.item()
            dist = self.policy.action_dist.proba_distribution(action_logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action.numpy()[0], value, log_prob.item()


class CustomPPO(PPO):
    # Need to define times_trained, episodes_completed and episode_rewards here
    # even though they could just be kept as defaut at 0 because otherwise we cannot load
    # them into the model after loading from a checkpoint
    def __init__(
        self,
        *args: Any,
        boss_name: Optional[str] = None,
        times_trained: int = 0,
        episodes_completed: int = 0,
        episode_rewards: Optional[List[float]] = None,
        **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)

        self.times_trained = times_trained
        self.boss_name = boss_name
        self.episodes_completed = episodes_completed

        self.episode_rewards: List[float] = episode_rewards if episode_rewards is not None else []
        self._act_graph: Optional[_CudaActGraph] = None

        # Initilalize logger or SB3 complains
        if not hasattr(self, '_logger') or self._logger is None:
            from stable_baselines3.common.logger import configure
            self._logger = configure()

        # Only reset buffer if it exists (it won't exist during .load())
        if hasattr(self, 'rollout_buffer') and self.rollout_buffer is not None:
            self.rollout_buffer.reset()
    

    @property
    def logger(self):
        return self._logger

    # Override load method to sneak in our own custom variables
    # Frankly there may be a better way to do this but I'm tired and 
    # if I keep trying I might claw my eyes out
    @classmethod
    def load(
        cls,
        path: str,
        device: str | torch.device = "auto",
        boss_name: Optional[str] = None,
        **kwargs: Any
    ) -> "CustomPPO":
        data, params, pytorch_variables = load_from_zip_file(path, device=device)

        boss_name = data.get("boss_name", None)
        times_trained = data.get("times_trained", 0)
        episodes_completed = data.get("episodes_completed", 0)
        episode_rewards = data.get("episode_rewards", [])

        model = cls(
            policy=data["policy_class"],
            env=None,
            device=device,
            boss_name=boss_name,
            times_trained=times_trained,
            episodes_completed=episodes_completed,
            episode_rewards=episode_rewards,
            _init_setup_model=False
        )

        model.__dict__.update(data)
        model.__dict__.update(kwargs)

        model._setup_model()
        model.set_parameters(params, exact_match=False)

        return model

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ["_act_graph"]

    def act_on_graph(self, obs: Any) -> Optional[Tuple[np.ndarray, float, float]]:
        """An action for one observation with its value and log-probability, or None without a GPU."""
        if self.device.type != "cuda" or not isinstance(self.policy.action_dist, MultiCategoricalDistribution):
            return None
        if self._act_graph is None:
            self._act_graph = _CudaActGraph(self.policy, obs)
        return self._act_graph.act(obs)
