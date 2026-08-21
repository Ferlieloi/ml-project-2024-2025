from datetime import datetime
import os
from ray.rllib.algorithms.algorithm import Algorithm as RLlibAlgorithm
from torch import nn
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
from pathlib import Path
import pettingzoo
from pettingzoo.utils import BaseWrapper
from pettingzoo.utils.env import AgentID, ObsType
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.columns import Columns
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import DefaultPPOTorchRLModule
from ray.rllib.core.rl_module import MultiRLModuleSpec, RLModuleSpec
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.tune.registry import register_env
import numpy as np
import torch
from submission_multi import CustomWrapper, ENV_SETTINGS
from utils import create_environment
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore", category=DeprecationWarning)

class TeammateAttention(nn.Module):
    def __init__(self, feature_dim=128, agents=2):
        super().__init__()
        self.agents = agents
        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid()
        )

    def forward(self, self_feat, teammate_feat):
        combined = torch.cat([self_feat, teammate_feat], dim=-1)
        gate = self.gate(combined)
        attended = teammate_feat * gate
        return torch.cat([self_feat, attended], dim=-1)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),  # 64 -> 32
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), # 32 -> 16
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1), # 16 -> 8
            nn.ReLU(),

            nn.Flatten()
        )

        self.fc = nn.Sequential(
            nn.Linear(128 * 8 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.encoder(x)
        return self.fc(x)

class CNNPlusStateModule(DefaultPPOTorchRLModule):
    """
    Splits observation into:
      - image part  → CNN
      - scalar part → small MLP
    then concatenates for the policy/value heads.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.num_agents = self.model_config.get("num_agents", 2) if hasattr(self, "model_config") else 2

        self.cnn = CNN()
        
        self.self_mlp = nn.Sequential(
            nn.Linear(4, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
        )
        if self.num_agents > 1:
            self.teammate_mlp = nn.Sequential(
                nn.Linear(4, 64), nn.ReLU(),
                nn.Linear(64, 128), nn.ReLU(),
            )

        if self.num_agents > 1:
            self.attention = TeammateAttention(feature_dim=128)
            cat_dim = 256 + 256 # cnn(256) + attention(256)
        else:
            cat_dim = 256 + 128 # cnn(256) + self_feat(128)

        self.encoder = nn.Sequential(
            nn.Linear(cat_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
        )

        ENCODER_OUT = 256
        pi_out_dim = list(self.lin1.parameters())[-1].shape[0]

        self.lin1 = nn.Linear(ENCODER_OUT, pi_out_dim)
        self.lin2 = nn.Linear(ENCODER_OUT, 1)

    def _encode_observation(self, obs):
        IMG_SIZE = 3 * 64 * 64
        img = obs[:, :IMG_SIZE].reshape(-1, 3, 64, 64)
        self_state = obs[:, IMG_SIZE:IMG_SIZE + 4]

        img_feat = self.cnn(img)
        self_feat = self.self_mlp(self_state)
        
        if self.num_agents > 1:
            teammate_state = obs[:, IMG_SIZE + 4:IMG_SIZE + 8]
            mate_feat = self.teammate_mlp(teammate_state)
            state_feat = self.attention(self_feat, mate_feat)
        else:
            state_feat = self_feat

        combined = torch.cat([img_feat, state_feat], dim=-1)
        return self.encoder(combined)

    def _forward(self, batch, **kwargs):
        obs = batch["obs"]
        encoder_out = self._encode_observation(obs)

        action_dist_inputs = self.lin1(encoder_out)
        values = self.lin2(encoder_out)
        
        return {
            Columns.ACTION_DIST_INPUTS: action_dist_inputs,
            Columns.VF_PREDS: values.squeeze(-1),
        }

    def _forward_inference(self, batch, **kwargs):
        return self._forward(batch, **kwargs)

    def _forward_exploration(self, batch, **kwargs):
        return self._forward(batch, **kwargs)

    def compute_values(self, batch, embeddings=None):
        if embeddings is not None:
            return self.lin2(embeddings).squeeze(-1)
        obs = batch[Columns.OBS]
        encoder_out = self._encode_observation(obs)
        return self.lin2(encoder_out).squeeze(-1)

    def _forward_train(self, batch, **kwargs):
        obs = batch[Columns.OBS]
        encoder_out = self._encode_observation(obs)
        action_dist_inputs = self.lin1(encoder_out)
        values = self.lin2(encoder_out)
        return {
            Columns.ACTION_DIST_INPUTS: action_dist_inputs,
            Columns.VF_PREDS: values.squeeze(-1),
        }

class RewardShapingWrapper(BaseWrapper):
    def __init__(self, env):
        super().__init__(env)
        cx, cy = 32, 32
        ys, xs = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
        self._step_count = 0
        self._dx = xs - cx
        self._dy = ys - cy
        self._dist = np.sqrt(self._dx**2 + self._dy**2) + 1e-8

    def reset(self, seed=None, options=None):
        self._step_count = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
            self._step_count += 1
            current_agent = self.agent_selection
            raw_obs = super().observe(current_agent)
            super().step(action)

            base_reward = self.rewards.get(current_agent, 0.0)
            if base_reward >= 1.0:
                self.rewards[current_agent] += 9.0 

            if self.truncations.get(current_agent, False):
                for agent in self.possible_agents:
                    if agent in self.rewards:
                        self.rewards[agent] -= 30.0/(1.0 + np.log1p(self._step_count))
            elif self.terminations.get(current_agent, False):
                self.rewards[current_agent] -= 20.0

            if current_agent not in self.rewards:
                return

            SPATIAL_SIZE = 3 * 64 * 64
            spatial = raw_obs[:SPATIAL_SIZE].reshape(3, 64, 64)

            heatmap = spatial[0]

            player_state = raw_obs[SPATIAL_SIZE : SPATIAL_SIZE + 4]

            heading_x = player_state[2]
            heading_y = player_state[3]

            alignment = (self._dx * heading_x + -self._dy * heading_y) / self._dist  
            cone_mask = alignment > 0.8 
            falloff = 1.0 / (1.0 + self._dist)

            aim_bonus = float(np.sum(heatmap * alignment * falloff * cone_mask)) * 0.08
            self.rewards[current_agent] += aim_bonus
            # small reward for seeing zombies
            heatmap_mass = float(np.sum(heatmap)) * 0.001
            self.rewards[current_agent] += heatmap_mass 
            SHOOT_ACTION = 2
            # Penalize shooting when not well-aimed
            if action == SHOOT_ACTION and aim_bonus < 0.6:
                self.rewards[current_agent] -= 1.0

def create_env(env_config):
    import os
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    env = create_environment(
        num_agents=env_config.get("num_agents", 2),
        visual_observation=True,
        frame_stack=env_config.get("frame_stack", 1),
        resize_dim=env_config.get("resize_dim", (64, 64)),
        max_zombies=env_config.get("num_zombies", 3),
        max_cycles=env_config.get("max_cycles", 2500),
    )
    env = CustomWrapper(env)
    env = RewardShapingWrapper(env)
    env = ParallelPettingZooEnv(pettingzoo.utils.conversions.aec_to_parallel(env))
    return env

def create_env_solo(env_config):
    import os
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    env = create_environment(
        num_agents=env_config.get("num_agents", 1),
        visual_observation=True,
        frame_stack=env_config.get("frame_stack", 1),
        resize_dim=env_config.get("resize_dim", (64, 64)),
        max_zombies=env_config.get("num_zombies", 2),
        max_cycles=env_config.get("max_cycles", 2500),
    )
    env = CustomWrapper(env)
    env = RewardShapingWrapper(env)
    env = ParallelPettingZooEnv(pettingzoo.utils.conversions.aec_to_parallel(env))
    return env

def algo_config(id_env, obs_space, act_space):
    SHARED_POLICY = "shared_policy"

    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=True,
            enable_env_runner_and_connector_v2=True,
        )
        .environment(env=id_env, disable_env_checking=True)
        .env_runners(
        num_env_runners = 5,
        num_cpus_per_env_runner = 1,  
        rollout_fragment_length = "auto",
        sample_timeout_s = 300,        
        )
        .resources(
            num_gpus=1,
        )
        .multi_agent(
            policies={
                SHARED_POLICY: (
                    None,
                    obs_space,
                    act_space,  
                    {},       
                )
            },
            policy_mapping_fn=lambda agent_id, *args, **kwargs: SHARED_POLICY,
            policies_to_train=[SHARED_POLICY],
        )
        .rl_module(
            rl_module_spec=MultiRLModuleSpec(
                rl_module_specs={
                    SHARED_POLICY: RLModuleSpec(
                        module_class=CNNPlusStateModule,
                        observation_space=obs_space,
                        action_space=act_space,
                        model_config={"num_agents": AGENTS},
                    )
                }
            )
        )
        .training(
            train_batch_size=4096,
            num_epochs=10,
            minibatch_size=256,
            lr=3e-4,
            gamma=0.99,
            entropy_coeff=[[0, 0.05], [1_000_000, 0.03], [3_000_000, 0.01], [5_000_000, 0.005]],
            clip_param=0.2,
            vf_loss_coeff=0.5,
            lambda_=0.95,
            kl_coeff=0.2,
            kl_target=0.01,
            vf_clip_param=10.0,
        )
        .debugging(log_level="WARNING")
    )
    return config

def training(checkpoint_path, max_iterations = 500, resume=False, agents = 2):
    import ray
    ray.init(
        ignore_reinit_error=True,
        runtime_env={"env_vars": {
            "SDL_VIDEODRIVER": "dummy",
            "SDL_AUDIODRIVER": "dummy",
        }}
    )
    id_env = "knights_archers_zombies_v10"
    if agents == 1:
        register_env(id_env, create_env_solo)
    else:
        register_env(id_env, create_env)

    env = create_env(ENV_SETTINGS) if agents == 2 else create_env_solo(ENV_SETTINGS)
    np.random.seed(42)
    torch.manual_seed(42)

    start_iteration = 0
    if resume:
        print(f"Restoring from checkpoint: {checkpoint_path}")
        algo = RLlibAlgorithm.from_checkpoint(checkpoint_path)

        import json
        rllib_json = os.path.join(checkpoint_path, "rllib_checkpoint.json")
        with open(rllib_json) as f:
            meta = json.load(f)
        start_iteration = meta.get("iteration", 0) + 1
        print(f"Resuming from iteration {start_iteration}")
    else:
        print(">>> Building algo...", flush=True)
        agent = list(env.agents)[0]
        config = algo_config(id_env, env.observation_space[agent], env.action_space[agent])
        
        algo = config.build_algo()
        print(">>> Algo built OK", flush=True)  
        
    for i in range(start_iteration, max_iterations):
        print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), flush=True)
        print(f">>> Calling algo.train() iter {i}", flush=True)
        result = algo.train()
        print(f">>> algo.train() returned iter {i}", flush=True)
        result.pop("config")
        if "env_runners" in result:
            mean_return = result["env_runners"].get("episode_return_mean", None)
            ep_len = result["env_runners"].get("episode_len_mean", None)
            print(f"[Iter {i}] mean_return={mean_return}  ep_len={ep_len}")

        if i % 5 == 0:
            save_result = algo.save(checkpoint_path)
            path_to_checkpoint = save_result.checkpoint.path
            print(
                f"An Algorithm checkpoint has been created inside directory: "
                f"'{path_to_checkpoint}'."
            )


if __name__ == "__main__":
    AGENTS = 2
    checkpoint_path = str(Path("results_2agents").resolve())
    training(checkpoint_path=checkpoint_path, max_iterations=500, resume=False, agents = AGENTS)
