import os
from typing import Optional, Dict, Any, List, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from policies import ActorFeaturesExtractor, AsymmetricActorCriticPolicy
from sb3_ppo_override import CustomPPO

model: Optional[CustomPPO] = None
obs_dim: Optional[int] = None
obs_type: Optional[str] = None          # 'vector', 'hybrid' or 'visual'
vector_obs_dim: Optional[int] = None    # Size of vector portion
visual_width: int = 0                   # Width of visual observation (0 if vector-only)
visual_height: int = 0                  # Height of visual observation (0 if vector-only)
visual_frames: int = 0                  # Latest frames the policy sees (0 if vector-only)
critic_state_dim: int = 0               # Full-state vector for asymmetric critic (0 if unused)
critic_state_source: Optional[str] = None  # 'trailing' (after frame) or 'leading' (before frame)

# Per worker, the frames its last action was chosen from, the latest last
frame_stacks: Dict[int, np.ndarray] = {}


class DummyEnv(gym.Env):
    """
    Minimal env to satisfy SB3.
    Supports vector-only, hybrid (vector + visual) and visual-only observations. The visual part
    is the latest few frames, stacked as channels.
    """

    def __init__(
        self, 
        obs_size: int, 
        action_space_shape: List[int] = None,
        observation_type: str = "vector",
        vector_obs_size: int = None,
        visual_w: int = 0,
        visual_h: int = 0,
        visual_f: int = 0,
        critic_state_size: int = 0,
    ) -> None:
        super().__init__()
        self.obs_size = obs_size
        self.observation_type = observation_type
        self.vector_obs_size = vector_obs_size if vector_obs_size else obs_size
        self.visual_width = visual_w
        self.visual_height = visual_h
        self.critic_state_size = critic_state_size

        if observation_type != "vector" and visual_w > 0 and visual_h > 0:
            # Dict observation space: the visual part, optionally the policy vector, and
            # optionally the full state for an asymmetric critic
            obs_spaces: Dict[str, spaces.Space] = {
                "visual": spaces.Box(0.0, 1.0, shape=(visual_f, visual_h, visual_w), dtype=np.float32)  # (C, H, W)
            }
            if observation_type == "hybrid":
                obs_spaces["vector"] = spaces.Box(0.0, 1.0, shape=(self.vector_obs_size,), dtype=np.float32)
            if critic_state_size > 0:
                obs_spaces["state"] = spaces.Box(0.0, 1.0, shape=(critic_state_size,), dtype=np.float32)
            self.observation_space = spaces.Dict(obs_spaces)
        else:
            # Flat observation space for vector-only
            self.observation_space = spaces.Box(0.0, 1.0, shape=(obs_size,), dtype=np.float32)
        
        self.action_space = spaces.MultiDiscrete(action_space_shape)

    def _make_obs(self) -> Any:
        """Create a zero observation matching the observation space."""
        if isinstance(self.observation_space, spaces.Dict):
            return {key: np.zeros(space.shape, dtype=np.float32) for key, space in self.observation_space.items()}
        return np.zeros(self.obs_size, dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        return self._make_obs(), {}

    def step(self, action: np.ndarray) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        return self._make_obs(), 0.0, True, False, {}


def normalize_boss_name(boss_name: str) -> str:
    return boss_name.replace(" ", "_").lower()


def checkpoint_path_for(boss_name: str) -> str:
    return f"models/{normalize_boss_name(boss_name)}/checkpoint.zip"


def initialize_model(
    obs_size: int, 
    boss_name: str, 
    action_space_shape: List[int] = None,
    observation_type: str = "vector",
    vector_obs_size: int = None,
    visual_w: int = 0,
    visual_h: int = 0,
    visual_f: int = 0,
    device: str = "auto",
) -> Dict[str, Any]:
    """Initialize or load the model; returns metadata about the initialization."""
    global model, obs_dim, obs_type, vector_obs_dim
    global visual_width, visual_height, visual_frames, critic_state_dim, critic_state_source

    obs_dim = obs_size
    obs_type = observation_type
    vector_obs_dim = vector_obs_size
    visual_width = visual_w
    visual_height = visual_h
    visual_frames = visual_f
    frame_stacks.clear()

    # Detect privileged full-state vector sent alongside the frame for an asymmetric critic:
    # - hybrid encounters like Karmelita append it after the frame ([vector | visual | state])
    # - visual-only encounters may send it before the frame ([state | visual])
    available_state_dim = 0
    available_state_source: Optional[str] = None
    if observation_type != "vector" and visual_w > 0 and visual_h > 0:
        frame_end = (vector_obs_size or 0) + visual_w * visual_h
        trailing = obs_size - frame_end
        if trailing > 0:
            available_state_dim = trailing
            available_state_source = "trailing"
        elif observation_type == "visual" and (vector_obs_size or 0) > 0:
            available_state_dim = vector_obs_size
            available_state_source = "leading"

    checkpoint_path = checkpoint_path_for(boss_name)
    is_visual = observation_type != "vector" and visual_w > 0 and visual_h > 0
    # The CNN trains several times faster on a GPU; SB3 recommends CPU for MLP-only policies
    if device == "auto" and not is_visual:
        device = "cpu"

    print(f"[RLCore] Observation type: {obs_type}")
    print(f"[RLCore] Total obs size: {obs_dim}, Vector obs size: {vector_obs_dim}")
    if is_visual:
        print(f"[RLCore] Visual obs: {visual_frames} frame(s) of {visual_width}x{visual_height}"
              + (", vector only used for critic/reward" if obs_type == "visual" else ""))
    print(f"[RLCore] Action space shape: {action_space_shape}")

    if os.path.exists(checkpoint_path):
        print(f"[RLCore] Loading checkpoint: {checkpoint_path}")
        model = CustomPPO.load(
            checkpoint_path,
            device=device,
        )
        has_state = isinstance(model.observation_space, spaces.Dict) and "state" in model.observation_space.spaces
        critic_state_dim = available_state_dim if has_state else 0
        critic_state_source = available_state_source if has_state else None

        expected_env = DummyEnv(
            obs_size,
            action_space_shape,
            observation_type=observation_type,
            vector_obs_size=vector_obs_size,
            visual_w=visual_w,
            visual_h=visual_h,
            visual_f=visual_f,
            critic_state_size=critic_state_dim,
        )
        if model.observation_space != expected_env.observation_space:
            raise ValueError(
                f"Checkpoint observation space {model.observation_space} does not match "
                f"encounter {expected_env.observation_space}")
        if model.action_space != expected_env.action_space:
            raise ValueError(
                f"Checkpoint action space {model.action_space} does not match "
                f"encounter {expected_env.action_space}")

        checkpoint_loaded = True
        # A checkpoint keeps the architecture it was saved with
        if is_visual and not model.policy_kwargs.get("features_extractor_kwargs", {}).get("normalized_image"):
            print("[RLCore] WARNING: this checkpoint is from before the CNN and flattens the screen into the MLP. "
                  "Delete it to start a new model that sees the screen through a CNN.")
        elif available_state_dim > 0 and not has_state:
            print("[RLCore] WARNING: this checkpoint predates the asymmetric critic / CoordImpalaCNN. "
                  "Move or delete it to start fresh with the new architecture.")
    else:
        critic_state_dim = available_state_dim
        critic_state_source = available_state_source
        env = DummyEnv(
            obs_size,
            action_space_shape,
            observation_type=observation_type,
            vector_obs_size=vector_obs_size,
            visual_w=visual_w,
            visual_h=visual_h,
            visual_f=visual_f,
            critic_state_size=critic_state_dim,
        )

        if is_visual:
            if critic_state_dim > 0:
                policy: Any = AsymmetricActorCriticPolicy
                policy_kwargs = dict(
                    net_arch=[256, 256, 128],
                    normalize_images=False,
                    features_extractor_class=ActorFeaturesExtractor,
                    features_extractor_kwargs=dict(normalized_image=True),
                )
                policy_desc = f"AsymmetricActorCriticPolicy (actor: CoordImpalaCNN, critic: {critic_state_dim}-dim state)"
            else:
                policy = "MultiInputPolicy"
                policy_kwargs = dict(
                    net_arch=[256, 256, 128],
                    normalize_images=False,
                    share_features_extractor=False,
                    features_extractor_class=ActorFeaturesExtractor,
                    features_extractor_kwargs=dict(normalized_image=True),
                )
                policy_desc = "MultiInputPolicy (separate CoordImpalaCNN for actor & critic)"
        else:
            policy = "MlpPolicy"
            policy_kwargs = dict(net_arch=[256, 256, 128])
            policy_desc = "MlpPolicy"

        print(f"[RLCore] No checkpoint found, initializing fresh model")
        print(f"[RLCore] Using policy: {policy_desc}")
        model = CustomPPO(
            policy,
            env,
            boss_name=normalize_boss_name(boss_name),
            verbose=1,
            n_steps=1024,
            batch_size=512,
            learning_rate=1e-4,
            ent_coef=0.005,
            clip_range=0.2,
            n_epochs=4,
            target_kl=0.02,
            gamma=0.99,
            gae_lambda=0.95,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            device=device,
        )
        checkpoint_loaded = False

        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        model.save(checkpoint_path)
        print(f"[RLCore] Saved initial checkpoint: {checkpoint_path}")

    return {
        "initialized": True,
        "boss_name": boss_name,
        "observation_size": obs_dim,
        "checkpoint_loaded": checkpoint_loaded,
    }


def _convert_to_obs(state: np.ndarray) -> Any:
    """Convert flat state array to observation format (flat, or dict with the one frame sent).
    Trailing state after the frame is routed to 'state' for the asymmetric critic when enabled."""
    state_arr = np.array(state, dtype=np.float32)
    if obs_type == "vector" or visual_width == 0:
        return state_arr
    frame_end = vector_obs_dim + visual_height * visual_width
    obs = {"visual": state_arr[vector_obs_dim:frame_end].reshape(1, visual_height, visual_width)}  # (C, H, W)
    if obs_type == "hybrid":
        # A copy: a slice would keep the whole state alive with every stored step
        obs["vector"] = state_arr[:vector_obs_dim].copy()
    if critic_state_dim > 0:
        if critic_state_source == "trailing":
            obs["state"] = state_arr[frame_end:].copy()
        elif critic_state_source == "leading":
            obs["state"] = state_arr[:vector_obs_dim].copy()
    return obs


def observe(worker: int, state: np.ndarray, episode_start: bool) -> Any:
    """A worker's observation, with the screen stacked on the frames before it this episode."""
    obs = _convert_to_obs(state)
    if isinstance(obs, dict):
        # An episode starts with copies of its first frame
        stack = frame_stacks.get(worker)
        if episode_start or stack is None:
            stack = np.repeat(obs["visual"], visual_frames, axis=0)
        else:
            stack = np.concatenate([stack[1:], obs["visual"]])
        frame_stacks[worker] = obs["visual"] = stack
    return obs


def forget(worker: int) -> None:
    """A worker disconnected: its next frame starts a new stack."""
    frame_stacks.pop(worker, None)
