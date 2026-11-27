from collections import deque
import numpy as np
from config import ACTIONS, ACTION_DELTAS, STEP_REWARD, GOAL_REWARD

def shortest_distances(env):
    distances = {env.goal: 0}
    queue = deque([env.goal])
    while queue:
        state = queue.popleft()
        for dr, dc in ACTION_DELTAS.values():
            prev = (state[0] + dr, state[1] + dc)
            if (env.in_bounds(prev) and prev not in env.obstacles
                    and prev not in distances):
                distances[prev] = distances[state] + 1
                queue.append(prev)
    return distances

def theoretical_tables(env, gamma):
    distances = shortest_distances(env)
    if env.start not in distances:
        raise ValueError("Goal is unreachable from start.")
    v_star = {}
    for state in env.states:
        if state == env.goal:
            v_star[state] = 0.0
        else:
            d = distances[state]
            v_star[state] = (
                sum((gamma ** k) * STEP_REWARD for k in range(d - 1))
                + (gamma ** (d - 1)) * GOAL_REWARD
            )

    q_star = {}
    for state in env.states:
        for action in ACTIONS:
            if state == env.goal:
                q_star[(state, action)] = 0.0
                continue
            dr, dc = ACTION_DELTAS[action]
            nxt = (state[0] + dr, state[1] + dc)
            if not env.in_bounds(nxt) or nxt in env.obstacles:
                reward, next_value = -5.0, v_star[state]
            elif nxt == env.goal:
                reward, next_value = GOAL_REWARD, 0.0
            else:
                reward, next_value = STEP_REWARD, v_star[nxt]
            q_star[(state, action)] = reward + gamma * next_value
    return distances, v_star, q_star

def value_sse(q_table, env, v_star):
    return sum(
        (v_star[s] - float(np.max(q_table[env.state_to_idx[s]]))) ** 2
        for s in env.states if s != env.goal
    )
