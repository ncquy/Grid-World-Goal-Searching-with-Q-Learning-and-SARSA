import numpy as np
from theoretical_solution import value_sse

def choose_action(q, state_idx, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(q.shape[1]))
    return int(rng.choice(np.flatnonzero(np.isclose(q[state_idx], q[state_idx].max()))))

def train_q_learning(env, cfg, seed, v_star=None):
    rng = np.random.default_rng(seed)
    q = np.zeros((len(env.states), len(env.actions)))
    records = []
    epsilon = cfg.epsilon_start
    for episode in range(1, cfg.episodes + 1):
        state = env.reset()
        total, success = 0.0, 0
        for step in range(1, cfg.max_steps_per_episode + 1):
            si = env.state_to_idx[state]
            ai = choose_action(q, si, epsilon, rng)
            nxt, reward, done, _ = env.step(env.actions[ai])
            ni = env.state_to_idx[nxt]
            target = reward if done else reward + cfg.gamma * np.max(q[ni])
            q[si, ai] += cfg.alpha * (target - q[si, ai])
            total += reward
            state = nxt
            if done:
                success = 1
                break
        epsilon = max(cfg.epsilon_min, epsilon * cfg.epsilon_decay)
        sse = value_sse(q, env, v_star) if v_star is not None and (
            episode == 1 or episode % cfg.sse_every == 0 or episode == cfg.episodes
        ) else float("nan")
        records.append(dict(algorithm="Q-learning", seed=seed, episode=episode,
                            epsilon=epsilon, **{"return": total}, steps=step,
                            success=success, sse=sse))
    return q, records
