import gymnasium
from gymnasium import spaces
from pettingzoo.utils import BaseWrapper
from pettingzoo.utils.env import AgentID, ObsType

ENV_SETTINGS = {
    "visual_observation": True,  # Set to True if using visual observations
    # the following parameters are only relevant if visual_observation is True
    "frame_stack": 2,  # Number of frames to stack (None for no stacking)
    "resize_dim": (15, 10),  # Tuple (width, height) to resize visual observations
}


class CustomWrapper(BaseWrapper):
    """
    An example of a custom wrapper that flattens the symbolic vector state of the environment.

    Wrappers are useful to do state pre-processing (e.g. feature engineering) that does not need to be learned by the agent.
    """

    def observation_space(self, agent: AgentID) -> gymnasium.spaces.Space:
        return spaces.flatten_space(super().observation_space(agent))

    def observe(self, agent: AgentID) -> ObsType | None:
        obs = super().observe(agent)
        flat_obs = obs.flatten()
        return flat_obs


class CustomPredictFunction:
    def __init__(self, env):
        self.env = env
        self.left = {}
        self.angle = {}
        self.step = {}
        for agent in env.possible_agents:
            self.left[agent] = True
            self.angle[agent] = 90
            self.step[agent] = 0
        

    def __call__(self, observation, agent, *args, **kwargs):
        angle = self.angle.get(agent, 0)
        self.step[agent] = self.step[agent] + 1
        if self.angle[agent] <= 10:
            self.left[agent] = False
        elif self.angle[agent] >= 170:
            self.left[agent] = True
  
        if self.step[agent] % 2 == 0:
            return 4
        elif self.left[agent]:
            self.angle[agent] = self.angle[agent] + -8
            return 2
        else:
            self.angle[agent] = self.angle[agent] + 8
            return 3