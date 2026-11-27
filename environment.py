from config import (
    ROWS, COLS, START, GOAL, WALLS, ACTIONS, ACTION_DELTAS,
    STEP_REWARD, GOAL_REWARD, INVALID_MOVE_REWARD,
)

def build_obstacles():
    obstacles = set()
    for row, first_col, last_col, opening in WALLS:
        for col in range(first_col, last_col + 1):
            cell = (row, col)
            if cell != opening:
                obstacles.add(cell)
    return obstacles

class GridWorld:
    def __init__(self):
        self.rows, self.cols = ROWS, COLS
        self.start, self.goal = START, GOAL
        self.actions = ACTIONS
        self.obstacles = build_obstacles()
        self.states = [
            (r, c) for r in range(ROWS) for c in range(COLS)
            if (r, c) not in self.obstacles
        ]
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}
        self.reset()

    def in_bounds(self, state):
        r, c = state
        return 0 <= r < self.rows and 0 <= c < self.cols

    def reset(self):
        self.state = self.start
        self.done = False
        return self.state

    def step(self, action):
        if action not in ACTION_DELTAS:
            raise ValueError(f"Unknown action: {action}")
        if self.done:
            raise RuntimeError("Episode ended; call reset() first.")
        dr, dc = ACTION_DELTAS[action]
        nxt = (self.state[0] + dr, self.state[1] + dc)

        if not self.in_bounds(nxt) or nxt in self.obstacles:
            return self.state, INVALID_MOVE_REWARD, False, {"invalid": True}
        if nxt == self.goal:
            self.state, self.done = nxt, True
            return nxt, GOAL_REWARD, True, {"invalid": False}
        self.state = nxt
        return nxt, STEP_REWARD, False, {"invalid": False}

    def render_ascii(self, path=None):
        path = set(path or [])
        lines = []
        for r in range(self.rows):
            cells = []
            for c in range(self.cols):
                s = (r, c)
                if s == self.start: cell = " S "
                elif s == self.goal: cell = " G "
                elif s in self.obstacles: cell = "###"
                elif s in path: cell = " * "
                else: cell = " . "
                cells.append(cell)
            lines.append("".join(cells))
        return "\n".join(lines)
