from pettingzoo.butterfly import knights_archers_zombies_v10
from pettingzoo.utils import wrappers
from pettingzoo.butterfly.knights_archers_zombies.src import constants as const


class DodgeRawEnv(knights_archers_zombies_v10.raw_env):

    def zombie_endscreen(self, run, zombie_list):
        # Instead of ending the game, remove zombies that go off-screen
        for zombie in list(zombie_list):  # Use list() to avoid modification during iteration
            if zombie.rect.y > const.SCREEN_HEIGHT - const.ZOMBIE_Y_SPEED:
                zombie_list.remove(zombie)  # Delete the zombie

        return run  # Keep the game running


def env(**kwargs):
    env = DodgeRawEnv(**kwargs)
    env = wrappers.AssertOutOfBoundsWrapper(env)
    env = wrappers.OrderEnforcingWrapper(env)
    return env