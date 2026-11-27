from dataclasses import dataclass

ROWS, COLS = 10, 12
START = (0, 0)
GOAL = (9, 11)

# (row, first_col, last_col inclusive, opening)
WALLS = [
    (1, 2, 9, (1, 6)),
    (3, 1, 7, (3, 3)),
    (5, 4, 10, (5, 8)),
    (7, 2, 8, (7, 5)),
]

ACTIONS = ("up", "down", "left", "right")
ACTION_DELTAS = {
    "up": (-1, 0), "down": (1, 0),
    "left": (0, -1), "right": (0, 1),
}

STEP_REWARD = -1.0
GOAL_REWARD = 10.0
INVALID_MOVE_REWARD = -5.0

@dataclass
class ExperimentConfig:
    alpha: float = 0.10
    gamma: float = 0.90
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    episodes: int = 5000
    max_steps_per_episode: int = 300
    seeds: int = 5
    seed_start: int = 100
    evaluation_max_steps: int = 300
    sse_every: int = 10
    moving_average_window: int = 100
