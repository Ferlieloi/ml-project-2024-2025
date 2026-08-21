import random
from matplotlib import colors
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

games = {
    "stagHunt": {
        "cooperate": {"cooperate": (1, 1), "defect": (0, 2 / 3)},
        "defect": {"cooperate": (2 / 3, 0), "defect": (2 / 3, 2 / 3)},
    },
    "subsidyGame": {
        "cooperate": {"cooperate": (12, 12), "defect": (0, 11)},
        "defect": {"cooperate": (11, 0), "defect": (10, 10)},
    },
    "prisonersDilemma": {
        "cooperate": {"cooperate": (-1, -1), "defect": (-4, 0)},
        "defect": {"cooperate": (0, -4), "defect": (-3, -3)},
    },
    "biasedRockPaperScissors": {
        "rock": {"rock": (0, 0), "paper": (-0.05, 0.05), "scissors": (0.25, -0.25)},
        "paper": {"rock": (0.05, -0.05), "paper": (0, 0), "scissors": (-0.5, 0.5)},
        "scissors": {"rock": (-0.25, 0.25), "paper": (0.5, -0.5), "scissors": (0, 0)},
    },
}


def getGameResults(player1, player2, game):
    return game[player1][player2]


class Player:
    def __init__(self, game):
        self.actions = list(game.keys())
        self.qTable = {action: 0.0 for action in self.actions}

    def getActionProbabilities(self):
        raise NotImplementedError("This method should be implemented by subclasses")

    def chooseAction(self):
        probabilities = self.getActionProbabilities()
        self.lastProbabilities = probabilities
        actions, probs = zip(*probabilities.items())
        return random.choices(actions, probs)[0]

    def updateQ(self, score, action):
        raise NotImplementedError("This method should be implemented by subclasses")


class QLearningPlayer(Player):
    def __init__(self, game, alpha=0.001, epsilon=0.1):
        super().__init__(game)
        self.alpha = alpha  # Learning rate
        self.epsilon = epsilon  # Exploration chance

    def getActionProbabilities(self):
        maxValue = max(self.qTable.values())
        bestActions = [
            action for action, value in self.qTable.items() if value == maxValue
        ]
        probabilities = {
            action: (
                (
                    (1 - self.epsilon) / len(bestActions)
                    + self.epsilon / len(self.actions)
                )
                if action in bestActions
                else self.epsilon / len(self.actions)
            )
            for action in self.actions
        }
        return probabilities

    def updateQ(self, score, action):
        self.qTable[action] = self.qTable[action] + self.alpha * (
            score - self.qTable[action]
        )


class BoltzmannPlayer(Player):
    FIELD_KAPPA = None

    def __init__(
        self,
        game,
        alpha=0.001,
        temperature=1.0,
        decay=1,
        frequency_adjusted=False,
        max_update_rate=1.0,
    ):
        super().__init__(game)
        self.alpha = alpha
        self.temperature = temperature
        self.decay = decay
        self.frequency_adjusted = frequency_adjusted
        self.max_update_rate = max_update_rate

    def getActionProbabilities(self):
        maxValue = max(self.qTable.values())
        expValues = {
            action: np.exp((value - maxValue) / self.temperature)
            for action, value in self.qTable.items()
        }
        totalExp = sum(expValues.values())
        probabilities = {
            action: expValues[action] / totalExp for action in self.actions
        }
        self.temperature *= self.decay
        return probabilities

    def _effective_learning_rate(self, action):
        if not self.frequency_adjusted:
            return self.alpha

        # FAQ corrects for the fact that ordinary Q-learning updates an action
        # only when it is sampled.  Its expected update then matches the
        # simultaneous-action assumption of the replicator equation.
        probability = max(self.lastProbabilities[action], 1e-12)
        return min(self.max_update_rate, self.alpha / probability)

    def updateQ(self, score, action):
        learning_rate = self._effective_learning_rate(action)
        self.qTable[action] = self.qTable[action] + learning_rate * (
            score - self.qTable[action]
        )


class LenientBoltzmannPlayer(BoltzmannPlayer):
    FIELD_KAPPA = 3

    def __init__(
        self,
        game,
        alpha=0.001,
        temperature=1.0,
        decay=1,
        kappa=3,
        frequency_adjusted=False,
        max_update_rate=1.0,
    ):
        super().__init__(
            game,
            alpha,
            temperature,
            decay,
            frequency_adjusted,
            max_update_rate,
        )

        self.kappa = int(kappa)
        if self.kappa < 1:
            raise ValueError("kappa must be at least 1")
        self.reward_buffers = {action: [] for action in self.actions}

    def updateQ(self, score, action):
        buffer = self.reward_buffers[action]
        buffer.append(score)
        if len(buffer) < self.kappa:
            return  # Not enough rewards yet to update Q-value
        target = max(buffer)  # Use the maximum reward in the buffer
        learning_rate = self._effective_learning_rate(action)
        self.qTable[action] += learning_rate * (target - self.qTable[action])
        buffer.clear()  # Clear the buffer after updating


def _set_probability_initialization(player, selected_action, probability):
    """Initialize a policy as closely as the player's policy class permits.

    Boltzmann policies can represent any interior probability exactly.  An
    epsilon-greedy policy cannot: for a two-action game its probabilities are
    epsilon/2, 1/2, or 1-epsilon/2.  Giving the Q-values the same ordering as
    the requested probabilities therefore selects the nearest attainable side
    instead of always making ``selected_action`` greedy.
    """
    probability = float(np.clip(probability, 0.0, 1.0))
    actions = player.actions
    if selected_action not in actions:
        raise ValueError(f"Unknown action: {selected_action}")
    if len(actions) < 2:
        raise ValueError("Policy initialization requires at least two actions")

    remaining = (1.0 - probability) / (len(actions) - 1)
    target_probs = np.array(
        [probability if action == selected_action else remaining for action in actions]
    )

    if isinstance(player, (BoltzmannPlayer, LenientBoltzmannPlayer)):
        target_probs = np.clip(target_probs, 1e-8, 1.0)
        q = player.temperature * np.log(target_probs)
        q -= np.mean(q)
    else:
        # Only the ranking (and ties) of Q-values affects epsilon-greedy.
        q = target_probs

    player.qTable = {action: float(q[i]) for i, action in enumerate(actions)}


def _set_policy_initialization(player, probabilities):
    """Initialize all action probabilities, used for the three-action game."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(player.actions),):
        raise ValueError("Initial policy has the wrong number of actions")
    if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("Initial policy must be a probability distribution")

    if isinstance(player, (BoltzmannPlayer, LenientBoltzmannPlayer)):
        probabilities = np.clip(probabilities, 1e-8, 1.0)
        probabilities /= probabilities.sum()
        q = player.temperature * np.log(probabilities)
        q -= np.mean(q)
    else:
        q = probabilities
    player.qTable = {
        action: float(q[i]) for i, action in enumerate(player.actions)
    }


def runExperiment(
    gameName,
    playerClass,
    steps=50000,
    randomize_init=None,
    init_probs=None,
    initial_policies=None,
    player_kwargs=None,
):
    game = games[gameName]
    player_kwargs = dict(player_kwargs or {})
    player1 = playerClass(game, **player_kwargs)
    player2 = playerClass(game, **player_kwargs)

    if initial_policies is not None:
        p1, p2 = initial_policies
        _set_policy_initialization(player1, p1)
        _set_policy_initialization(player2, p2)
    elif init_probs is not None:
        for action, (p1, p2) in init_probs.items():
            _set_probability_initialization(player1, action, p1)
            _set_probability_initialization(player2, action, p2)
    elif randomize_init is not None:
        for action in randomize_init:
            p1, p2 = _sampleEdgeInit()
            _set_probability_initialization(player1, action, p1)
            _set_probability_initialization(player2, action, p2)

    gameHistory = {
        "player1": {"actions": [], "qTable": [], "probabilities": []},
        "player2": {"actions": [], "qTable": [], "probabilities": []},
    }

    for _ in range(steps):
        action1 = player1.chooseAction()
        action2 = player2.chooseAction()
        probabilities1 = player1.lastProbabilities
        probabilities2 = player2.lastProbabilities
        score1, score2 = getGameResults(action1, action2, game)
        player1.updateQ(score1, action1)
        player2.updateQ(score2, action2)

        gameHistory["player1"]["actions"].append(action1)
        gameHistory["player1"]["qTable"].append(player1.qTable.copy())
        gameHistory["player1"]["probabilities"].append(probabilities1.copy())
        gameHistory["player2"]["actions"].append(action2)
        gameHistory["player2"]["qTable"].append(player2.qTable.copy())
        gameHistory["player2"]["probabilities"].append(probabilities2.copy())

    return gameHistory


def averageActionProbabilities(probabilities1, probabilities2, windowSize=30):
    actions = probabilities1[0].keys()
    averageActionProbabilities = {
        "player1": {action: [] for action in actions},
        "player2": {action: [] for action in actions},
    }

    for action in actions:
        for i in range(len(probabilities1) - windowSize + 1):
            avg1 = (
                sum(p[action] for p in probabilities1[i : i + windowSize]) / windowSize
            )
            avg2 = (
                sum(p[action] for p in probabilities2[i : i + windowSize]) / windowSize
            )

            averageActionProbabilities["player1"][action].append(avg1)
            averageActionProbabilities["player2"][action].append(avg2)

    return averageActionProbabilities


def getCumulativeTrace(gameHistory):
    actions = gameHistory["player1"]["probabilities"][0].keys()
    cumulativeTrace = {
        "player1": {
            action: [gameHistory["player1"]["probabilities"][0][action]]
            for action in actions
        },
        "player2": {
            action: [gameHistory["player2"]["probabilities"][0][action]]
            for action in actions
        },
    }
    players = ["player1", "player2"]
    for i in range(1, len(gameHistory["player1"]["probabilities"])):
        for player in players:
            for action in actions:
                p = (i / (i + 1)) * cumulativeTrace[player][action][i - 1] + (
                    1 / (i + 1)
                ) * gameHistory[player]["probabilities"][i][action]
                cumulativeTrace[player][action].append(p)

    return cumulativeTrace


def getAlpha(index):
    if index == 0:
        alpha = 1.0
    else:
        alpha = 0.3
    return alpha


def expected_lenient_payoffs(A, opponent, kappa=1):
    """
    Expected reward when kappa independent rewards are sampled
    for an action and the maximum reward is used.

    This implements Eq. (11) from Bloembergen et al. (2015).
    """
    A = np.asarray(A, dtype=float)
    opponent = np.asarray(opponent, dtype=float)

    if kappa < 1:
        raise ValueError("kappa must be >= 1")

    out = np.zeros(A.shape[0], dtype=float)

    for i in range(A.shape[0]):
        row = A[i]

        for value in np.unique(row):
            equal_mask = np.isclose(row, value)
            less_mask = row < value
            less_equal_mask = row <= value

            p_less = opponent[less_mask].sum()
            p_less_equal = opponent[less_equal_mask].sum()

            # Probability that the maximum of kappa samples
            # is exactly `value`.
            probability_max_is_value = p_less_equal**kappa - p_less**kappa

            out[i] += value * probability_max_is_value

    return out


def _payoff_matrices(gameName):
    game = games[gameName]
    actions = list(game.keys())
    n = len(actions)
    A = np.array([[game[a][b][0] for b in actions] for a in actions], dtype=float)
    B = np.array([[game[a][b][1] for b in actions] for a in actions], dtype=float)

    return actions, A, B


def boltzmann_replicator_derivatives(
    A, B, x, y, temperature1=1.0, temperature2=1.0, alpha=0.001, kappa=None
):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if kappa is None or kappa == 1:
        u = A @ y
        w = B.T @ x
    else:
        u = expected_lenient_payoffs(A, y, kappa=kappa)
        w = expected_lenient_payoffs(B.T, x, kappa=kappa)
    eps = 1e-12

    x = np.clip(x, eps, None)
    y = np.clip(y, eps, None)

    # Renormalize because clipping technically changes the sum.
    x = x / x.sum()
    y = y / y.sum()

    xbar = np.dot(x, u)
    ybar = np.dot(y, w)

    entropy_x = np.sum(x * np.log(x))
    entropy_y = np.sum(y * np.log(y))
    dx = alpha * x * (
        (u - xbar) / temperature1
        + entropy_x
        - np.log(x)
    )
    dy = alpha * y * (
        (w - ybar) / temperature2
        + entropy_y
        - np.log(y)
    )
    return dx, dy, u, w

def computeReplicatorField(
    gameName,
    action=None,
    temperature1=1.0,
    temperature2=1.0,
    grid_points=25,
    kappa=None,
):
    actions, A, B = _payoff_matrices(gameName)
    if len(actions) != 2:
        raise ValueError("This function currently only supports 2x2 games.")
    if action is None:
        action = actions[0]
    if action not in actions:
        raise ValueError(f"Unknown action {action!r} for game {gameName!r}")
    action_index = actions.index(action)
    other_index = 1 - action_index

    p = np.linspace(0.02, 0.98, grid_points)
    q = np.linspace(0.02, 0.98, grid_points)
    X, Y = np.meshgrid(p, q)
    dX = np.zeros_like(X)
    dY = np.zeros_like(Y)
    for r in range(X.shape[0]):
        for c in range(X.shape[1]):
            x = np.empty(2, dtype=float)
            y = np.empty(2, dtype=float)
            x[action_index] = X[r, c]
            x[other_index] = 1.0 - X[r, c]
            y[action_index] = Y[r, c]
            y[other_index] = 1.0 - Y[r, c]
            dx, dy, _, _ = boltzmann_replicator_derivatives(
                A,
                B,
                x,
                y,
                temperature1=temperature1,
                temperature2=temperature2,
                kappa=kappa,
            )
            dX[r, c] = dx[action_index]
            dY[r, c] = dy[action_index]
    return X, Y, dX, dY


def simplex_vertices():
    return np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])


def barycentric_to_cartesian(probs):
    return np.asarray(probs, dtype=float) @ simplex_vertices()


def _simplex_grid(grid_points=15, eps=1e-3):
    for i in range(grid_points + 1):
        for j in range(grid_points + 1 - i):
            p = np.array(
                [i / grid_points, j / grid_points, 1.0 - (i + j) / grid_points],
                dtype=float,
            )
            if np.all(p > eps):
                yield p


def symmetric_zero_sum_equilibrium(A):
    """Return the fully mixed equilibrium of a symmetric zero-sum game."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    system = np.block(
        [
            [A, -np.ones((n, 1))],
            [np.ones((1, n)), np.zeros((1, 1))],
        ]
    )
    rhs = np.concatenate((np.zeros(n), [1.0]))
    try:
        probabilities = np.linalg.solve(system, rhs)[:n]
    except np.linalg.LinAlgError:
        return None
    if np.any(probabilities < -1e-9):
        return None
    probabilities = np.clip(probabilities, 0.0, None)
    return probabilities / probabilities.sum()


def plotBiasedRPS_Simplex(
    gameName="biasedRockPaperScissors",
    playerClass=BoltzmannPlayer,
    kappa=None,
    temperature=1.0,
    num_runs=10,
    steps=50000,
    player_kwargs=None,
    show_conditional_field=True,
    ax=None,
):
    actions, A, B = _payoff_matrices(gameName)
    if len(actions) != 3:
        raise ValueError("This function currently only supports 3x3 games.")
    V = simplex_vertices()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 7))
    else:
        fig = ax.figure
    boundary = np.vstack([V, V[0]])
    ax.plot(boundary[:, 0], boundary[:, 1], color="black", linewidth=2)

    kwargs = dict(player_kwargs or {})
    if show_conditional_field and issubclass(playerClass, BoltzmannPlayer):
        # Equation (10) is exact for FAQ/LFAQ.  Keep ordinary Boltzmann as
        # the class default, but opt into frequency adjustment when the plot
        # explicitly requests the corresponding analytical field.
        kwargs.setdefault("frequency_adjusted", True)
    field_matches_player = kwargs.get("frequency_adjusted", False)
    show_field = (
        show_conditional_field
        and issubclass(playerClass, BoltzmannPlayer)
        and field_matches_player
    )

    if show_field:
        for p in _simplex_grid(grid_points=15):
            dx, _, _, _ = boltzmann_replicator_derivatives(
                A,
                B,
                p,
                p,
                temperature1=temperature,
                temperature2=temperature,
                kappa=kappa,
            )
            start = barycentric_to_cartesian(p)
            vec = dx @ V
            norm = np.linalg.norm(vec)
            if norm < 1e-10:
                continue
            vec /= norm
            ax.quiver(
                start[0],
                start[1],
                vec[0],
                vec[1],
                angles="xy",
                scale_units="xy",
                scale=24,
                color="gray",
                alpha=0.45,
                width=0.003,
                headwidth=5,
                headlength=5,
            )

    effective_runs = max(num_runs, len(actions)) if issubclass(
        playerClass, QLearningPlayer
    ) else num_runs
    for run_index in range(effective_runs):
        if issubclass(playerClass, QLearningPlayer):
            # Cycle through all pure-action preferences so that every simplex
            # vertex is represented, even for a small requested run count.
            preferred = run_index % len(actions)
            initial_policy = np.full(len(actions), 0.05)
            initial_policy[preferred] = 0.90
        else:
            # The 2-D field is the symmetric x=y slice of the full 4-D joint
            # policy space, so use the same initial policy for both players.
            initial_policy = np.random.dirichlet(np.ones(len(actions)))
        initial_policies = (initial_policy, initial_policy.copy())
        h = runExperiment(
            gameName,
            playerClass,
            steps=steps,
            initial_policies=initial_policies,
            player_kwargs=kwargs,
        )
        if issubclass(playerClass, QLearningPlayer):
            traces = getEmpiricalActionTrace(h)
            burn_in = min(200, steps - 1)
            p1 = np.column_stack(
                [traces["player1"][a][burn_in:] for a in actions]
            )
            p2 = np.column_stack(
                [traces["player2"][a][burn_in:] for a in actions]
            )
        else:
            p1 = np.array(
                [
                    [h["player1"]["probabilities"][t][a] for a in actions]
                    for t in range(steps)
                ]
            )
            p2 = np.array(
                [
                    [h["player2"]["probabilities"][t][a] for a in actions]
                    for t in range(steps)
                ]
            )
        xy1, xy2 = p1 @ V, p2 @ V
        stride = max(1, len(xy1) // 5000)
        ax.plot(xy1[::stride, 0], xy1[::stride, 1], color="black", linewidth=1.0)
        ax.plot(
            xy2[::stride, 0],
            xy2[::stride, 1],
            color="black",
            linewidth=1.0,
            linestyle="--",
        )
        ax.plot(xy1[0, 0], xy1[0, 1], "o", color="tab:blue", markersize=4)
        ax.plot(xy2[0, 0], xy2[0, 1], "o", color="tab:blue", markersize=4)
        ax.plot(xy1[-1, 0], xy1[-1, 1], "o", color="tab:red", markersize=4)
        ax.plot(xy2[-1, 0], xy2[-1, 1], "o", color="tab:red", markersize=4)

    for i, action in enumerate(actions):
        ax.text(V[i, 0], V[i, 1] + 0.04, action, fontsize=12, ha="center")

    nash = symmetric_zero_sum_equilibrium(A)
    if nash is not None:
        nash_xy = barycentric_to_cartesian(nash)
        ax.plot(
            nash_xy[0],
            nash_xy[1],
            marker="X",
            color="tab:green",
            markeredgecolor="black",
            markersize=8,
            linestyle="none",
            zorder=7,
            label="mixed Nash equilibrium",
        )
        ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_axis_off()
    if issubclass(playerClass, LenientBoltzmannPlayer) and field_matches_player:
        label = "Lenient Boltzmann (LFAQ)"
    elif issubclass(playerClass, BoltzmannPlayer) and field_matches_player:
        label = "Boltzmann (FAQ)"
    else:
        label = playerClass.__name__
    field_note = (
        "; field = symmetric-policy slice"
        if show_field
        else ""
    )
    ax.set_title(
        f"{label}\n"
        f"solid = player 1, dashed = player 2{field_note}"
    )
    return fig, ax


def getInstantaneousTrace(gameHistory):
    actions = gameHistory["player1"]["probabilities"][0].keys()

    trace = {
        "player1": {action: [] for action in actions},
        "player2": {action: [] for action in actions},
    }

    for t in range(len(gameHistory["player1"]["probabilities"])):
        for player in ["player1", "player2"]:
            for action in actions:
                trace[player][action].append(
                    gameHistory[player]["probabilities"][t][action]
                )

    return trace


def getEmpiricalActionTrace(gameHistory, window_size=None):
    """Return empirical action frequencies for both players.

    With ``window_size=None`` the estimate is cumulative.  Otherwise it is a
    trailing fixed-window frequency, which shows policy changes without the
    corner-to-corner jumps of the instantaneous epsilon-greedy policy.
    """
    actions = list(gameHistory["player1"]["probabilities"][0].keys())
    history_length = len(gameHistory["player1"]["actions"])
    if window_size is not None:
        window_size = int(window_size)
        if not 1 <= window_size <= history_length:
            raise ValueError("window_size must be between 1 and the history length")

    trace = {
        "player1": {action: [] for action in actions},
        "player2": {action: [] for action in actions},
    }

    for player in ["player1", "player2"]:
        selected_actions = np.asarray(gameHistory[player]["actions"])
        for action in actions:
            indicators = (selected_actions == action).astype(float)
            cumulative = np.concatenate(([0.0], np.cumsum(indicators)))
            if window_size is None:
                denominator = np.arange(1, len(selected_actions) + 1, dtype=float)
                frequencies = cumulative[1:] / denominator
            else:
                frequencies = (
                    cumulative[window_size:] - cumulative[:-window_size]
                ) / window_size
            trace[player][action] = frequencies.tolist()

    return trace


def plotQValues(gameHistories, game_name, plotMode="cumulativeTraces"):
    x_steps = [i for i in range(len(gameHistories[0]["player1"]["qTable"]))]
    actions = list(gameHistories[0]["player1"]["qTable"][0].keys())

    colors = plt.cm.hsv(np.linspace(0, 1, len(actions), endpoint=False))
    action_colors = {action: colors[i] for i, action in enumerate(actions)}

    plt.figure(figsize=(8, 5))
    if plotMode == "actionProbabilities":
        ylabel = "Action Probability"
        windowSize = 30
        x_steps = x_steps[windowSize - 1 :]

        for i in range(len(gameHistories)):
            alpha = getAlpha(i)
            averageProbabilities = averageActionProbabilities(
                gameHistories[i]["player1"]["probabilities"],
                gameHistories[i]["player2"]["probabilities"],
                windowSize=windowSize,
            )

            for action in actions:
                label1 = f"P1 {action}" if i == 0 else None
                label2 = f"P2 {action}" if i == 0 else None
                plt.plot(
                    x_steps,
                    averageProbabilities["player1"][action],
                    color=action_colors[action],
                    linestyle="-",
                    linewidth=1.6,
                    alpha=alpha,
                    label=label1,
                )
                plt.plot(
                    x_steps,
                    averageProbabilities["player2"][action],
                    color=action_colors[action],
                    linestyle="--",
                    linewidth=2.8,
                    alpha=alpha,
                    label=label2,
                )

    elif plotMode == "qValues":
        ylabel = "Q value"
        for i in range(len(gameHistories)):
            alpha = getAlpha(i)
            for action in actions:
                label1 = f"P1 {action}" if i == 0 else None
                label2 = f"P2 {action}" if i == 0 else None
                p1_series = [q[action] for q in gameHistories[i]["player1"]["qTable"]]
                p2_series = [q[action] for q in gameHistories[i]["player2"]["qTable"]]

                plt.plot(
                    x_steps,
                    p1_series,
                    color=action_colors[action],
                    linestyle="-",
                    linewidth=1.6,
                    alpha=alpha,
                    label=label1,
                )
                plt.plot(
                    x_steps,
                    p2_series,
                    color=action_colors[action],
                    linestyle="--",
                    linewidth=2.8,
                    alpha=alpha,
                    label=label2,
                )

    elif plotMode == "cumulativeTraces":
        ylabel = "Cumulative Trace"
        for i in range(len(gameHistories)):
            alpha = getAlpha(i)
            traces = getCumulativeTrace(gameHistories[i])
            for action in actions:
                label1 = f"P1 {action}" if i == 0 else None
                label2 = f"P2 {action}" if i == 0 else None
                plt.plot(
                    x_steps,
                    traces["player1"][action],
                    color=action_colors[action],
                    linestyle="-",
                    linewidth=1.6,
                    alpha=alpha,
                    label=label1,
                )
                plt.plot(
                    x_steps,
                    traces["player2"][action],
                    color=action_colors[action],
                    linestyle="--",
                    linewidth=2.8,
                    alpha=alpha,
                    label=label2,
                )

    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    plt.title("Q-learning on " + game_name)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def _plotTrajectoriesOnAxis(
    ax,
    gameName,
    playerClass,
    action,
    num_runs=10,
    steps=50000,
    show_vector_field=True,
    player_kwargs=None,
):
    kwargs = dict(player_kwargs or {})
    if show_vector_field and issubclass(playerClass, BoltzmannPlayer):
        # The plotted replicator field is the FAQ/LFAQ model.  Ordinary
        # sampled-action Boltzmann remains available by setting
        # show_vector_field=False (or frequency_adjusted=False explicitly).
        kwargs.setdefault("frequency_adjusted", True)
    field_matches_player = kwargs.get("frequency_adjusted", False)

    # The analytical field requested by the assignment is derived for the
    # smooth frequency-adjusted Boltzmann policies, not epsilon-greedy or
    # ordinary sampled-action Boltzmann Q-learning.
    if (
        show_vector_field
        and issubclass(playerClass, BoltzmannPlayer)
        and field_matches_player
    ):
        field_kappa = kwargs.get(
            "kappa", getattr(playerClass, "FIELD_KAPPA", None)
        )
        temperature = kwargs.get("temperature", 1.0)
        X, Y, dX, dY = computeReplicatorField(
            gameName,
            action=action,
            temperature1=temperature,
            temperature2=temperature,
            grid_points=10,
            kappa=field_kappa,
        )
        norm = np.sqrt(dX**2 + dY**2) + 1e-10
        ax.quiver(
            X,
            Y,
            dX / norm,
            dY / norm,
            angles="xy",
            scale_units="xy",
            scale=25,
            color="gray",
            alpha=0.6,
            width=0.003,
            headwidth=5,
            headlength=5,
        )

    effective_runs = max(num_runs, 4) if issubclass(
        playerClass, QLearningPlayer
    ) else num_runs
    q_corners = [(0.90, 0.90), (0.90, 0.10), (0.10, 0.90), (0.10, 0.10)]

    for run_index in range(effective_runs):
        if issubclass(playerClass, QLearningPlayer):
            # Epsilon-greedy cannot represent arbitrary interior policies.
            # Cycle through all four attainable preference combinations so
            # every corner is always represented.
            p1_init, p2_init = q_corners[run_index % len(q_corners)]
        else:
            p1_init, p2_init = _sampleEdgeInit()
        history = runExperiment(
            gameName,
            playerClass,
            steps=steps,
            init_probs={action: (p1_init, p2_init)},
            player_kwargs=kwargs,
        )
        if issubclass(playerClass, QLearningPlayer):
            # An epsilon-greedy policy is discontinuous: with two actions and
            # epsilon=0.1, each action probability is normally only 0.05 or
            # 0.95.  Connecting the instantaneous policies therefore draws
            # misleading rectangles.  The assignment asks for empirical
            # time-averaged trajectories, so use cumulative frequencies of
            # the actions actually selected.  Omitting the short initial
            # prefix avoids corner-to-corner jumps caused by tiny samples.
            traces = getEmpiricalActionTrace(history)
        else:
            # Keep the smooth Boltzmann policy itself here so it can be
            # compared directly with its analytical vector field.
            traces = getInstantaneousTrace(history)
        x = np.array(traces["player1"][action])
        y = np.array(traces["player2"][action])
        if issubclass(playerClass, QLearningPlayer):
            burn_in = min(200, len(x) - 1)
            x = x[burn_in:]
            y = y[burn_in:]

        stride = max(1, len(x) // 5000)
        ax.plot(x[::stride], y[::stride], color="black", linewidth=1.0, alpha=0.4)
        ax.plot(x[0], y[0], "o", color="blue", markersize=6, zorder=5)
        ax.plot(x[-1], y[-1], "o", color="red", markersize=6, zorder=5)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"p1({action})")
    ax.set_ylabel(f"p2({action})")
    ax.grid(True, alpha=0.25)


def plotEmpiricalTrajectories(
    gameName,
    playerClass,
    num_runs=10,
    steps=50000,
    show_vector_field=True,
    randomize_init=None,
):
    game = games[gameName]
    action = randomize_init[0] if randomize_init else list(game.keys())[0]

    fig, ax = plt.subplots(figsize=(7, 7))
    _plotTrajectoriesOnAxis(
        ax, gameName, playerClass, action, num_runs, steps, show_vector_field
    )
    ax.set_title(f"Empirical trajectories — {gameName}")
    plt.tight_layout()
    plt.show()


def plotAllCombinations(
    playerClasses,
    playerClassNames=None,
    num_runs=5,
    steps=50000,
    show_vector_field=True,
):
    if playerClassNames is None:
        playerClassNames = []
        for cls in playerClasses:
            if show_vector_field and issubclass(cls, LenientBoltzmannPlayer):
                playerClassNames.append("Lenient Boltzmann (LFAQ)")
            elif show_vector_field and issubclass(cls, BoltzmannPlayer):
                playerClassNames.append("Boltzmann (FAQ)")
            else:
                playerClassNames.append(cls.__name__)

    for gameName, game in games.items():
        if gameName == "biasedRockPaperScissors":
            fig, axes = plt.subplots(
                1,
                len(playerClasses),
                figsize=(7 * len(playerClasses), 6.5),
                squeeze=False,
            )
            fig.suptitle(gameName, fontsize=16, fontweight="bold")
            for col, (playerClass, cls_name) in enumerate(
                zip(playerClasses, playerClassNames)
            ):
                print(f"  {gameName} | {cls_name}")
                plotBiasedRPS_Simplex(
                    gameName=gameName,
                    playerClass=playerClass,
                    kappa=getattr(playerClass, "FIELD_KAPPA", None),
                    temperature=1.0,
                    num_runs=num_runs,
                    steps=steps,
                    show_conditional_field=show_vector_field,
                    ax=axes[0][col],
                )
        else:
            # A two-action policy has only one independent coordinate:
            # p(a2) = 1 - p(a1).  Plotting the second action would only mirror
            # both axes and duplicate the information in this panel.
            actions = [next(iter(game))]
            n_rows = len(playerClasses)
            n_cols = 1

            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(6.2, 5.2 * n_rows),
                squeeze=False,
            )
            fig.suptitle(gameName, fontsize=16, fontweight="bold", y=1.01)

            for row, (playerClass, cls_name) in enumerate(
                zip(playerClasses, playerClassNames)
            ):
                for col, action in enumerate(actions):
                    ax = axes[row][col]
                    print(f"  {gameName} | {cls_name} | action={action}")
                    _plotTrajectoriesOnAxis(
                        ax,
                        gameName,
                        playerClass,
                        action,
                        num_runs=num_runs,
                        steps=steps,
                        show_vector_field=show_vector_field,
                    )
                    if col == 0:
                        ax.set_ylabel(f"{cls_name}\n\np2({action})")
                    title = f"action shown: {action}"
                    if issubclass(playerClass, QLearningPlayer):
                        title += " (time-averaged)"
                    ax.set_title(title, fontsize=9)
        if gameName == "biasedRockPaperScissors":
            fig.tight_layout(rect=(0, 0, 1, 0.90))
        else:
            fig.tight_layout()
        fig.savefig(f"trajectories_{gameName}.png", dpi=100, bbox_inches="tight")
        fig.savefig(f"trajectories_{gameName}.pdf", bbox_inches="tight")
        plt.close(fig)


def _sampleEdgeInit():
    edge = random.choice(["top", "bottom", "left", "right"])
    lo, hi = 0.05, 0.95
    if edge == "top":
        return random.uniform(lo, hi), random.uniform(0.85, hi)
    elif edge == "bottom":
        return random.uniform(lo, hi), random.uniform(lo, 0.15)
    elif edge == "left":
        return random.uniform(lo, 0.15), random.uniform(lo, hi)
    else:  # right
        return random.uniform(0.85, hi), random.uniform(lo, hi)


def runAndPlot(
    gameName, playerClass, plotMode="cumulativeTraces", amount=1, steps=50000
):
    gameHistories = []
    for _ in range(amount):
        gameHistories.append(runExperiment(gameName, playerClass, steps))

    plotQValues(gameHistories, gameName, plotMode=plotMode)


def main():
    player_classes = [QLearningPlayer, BoltzmannPlayer, LenientBoltzmannPlayer]
    plotAllCombinations(
        playerClasses=player_classes,
        num_runs=20,
        steps=50000,
        show_vector_field=True,
    )


if __name__ == "__main__":
    main()
