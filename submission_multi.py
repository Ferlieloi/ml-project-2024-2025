"""Template of your submission file for Task 4 (multi agent KAZ).
The template is identical to the one for Task 3, but it will be used in the tournament for Task 4.
"""

import gymnasium
from pettingzoo.utils import BaseWrapper
from pettingzoo.utils.env import AgentID, ObsType
import os
import numpy as np
import torch
from vision_model import load_vision_model, predict_heatmap, extract_player_state
from ray.rllib.core.rl_module import MultiRLModule
from zombie_features import build_features, detect_zombies

ENV_SETTINGS = {
    "visual_observation": True,  # Set to True if using visual observations
    # the following parameters are only relevant if visual_observation is True
    "frame_stack": 1,  # Number of frames to stack (None for no stacking)
    "resize_dim": (64, 64),  # Tuple (width, height) to resize visual observations
}



class CustomWrapper(BaseWrapper):
    """
    Wrapper to use to add state pre-processing (feature engineering)
    """
    IMG_SIZE = 64
    CHANNELS = 3

    def __init__(self, env):
        super().__init__(env)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        current_dir = os.path.dirname(os.path.abspath(__file__))
        checkpoint_path = os.path.join(current_dir, "models_2agents", "low_res_few_zombies_phase5_STN_True.pt")
        self.vision_model = load_vision_model(checkpoint_path)
        self.vision_model.to(self.device)
        self.vision_model.eval()

        from bounding_box_model import ZombieBoundingBoxModel
        self.bbox_model = ZombieBoundingBoxModel(checkpoint_path=os.path.join(current_dir, "models", "low_res_few_zombies_phase5_STN_True.pt"), device=self.device)
        self.bbox_model.model.eval()

    def observation_space(self, agent: AgentID) -> gymnasium.spaces.Space:

            return gymnasium.spaces.Box(
                low=-1,
                high=1,
                shape=(14,),
                dtype=np.float32
            )

    def observe(self, agent):
            obs = super().observe(agent)
            player_state = extract_player_state(
                super().unwrapped,
                agent
            )
            if isinstance(player_state, tuple):
                me_state, team_state = player_state
                states = np.concatenate([me_state, team_state]).astype(np.float32)
            else:
                states = np.asarray(player_state, dtype=np.float32)

            image = obs.reshape(64, 64)
            centers = detect_zombies(image, self.bbox_model)
            heading_x = states[2]
            heading_y = states[3]
            return build_features(centers, heading_x, heading_y)



class CustomPredictFunction:
    """Function to use to load the trained model and predict the action"""

    def __init__(self, env: gymnasium.Env):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # Load the agent model from rllib checkpoint
        checkpoint_path = os.path.join(current_dir, "results_2agents", "learner_group", "learner", "rl_module")
        self.modules = MultiRLModule.from_checkpoint(checkpoint_path)

    def __call__(self, observation, agent, *args, **kwargs):
        rl_module = self.modules["shared_policy"]

        obs = np.asarray(observation, dtype=np.float32)

        device = next(rl_module.parameters()).device

        obs_tensor = torch.tensor(
            obs,
            dtype=torch.float32,
            device=device
        ).unsqueeze(0)

        fwd_ins = {
            "obs": obs_tensor
        }

        with torch.no_grad():
            fwd_outputs = rl_module.forward_inference(fwd_ins)

        action_dist_class = rl_module.get_inference_action_dist_cls()

        action_dist = action_dist_class.from_logits(
            fwd_outputs["action_dist_inputs"]
        )

        action = action_dist.sample()[0].cpu().numpy()

        return action
