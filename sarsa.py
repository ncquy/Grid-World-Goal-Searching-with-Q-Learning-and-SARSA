import numpy as np
from q_learning import choose_action
from theoretical_solution import value_sse

def train_sarsa(env, cfg, seed, v_star=None):
    rng = np.random.default_rng(seed)
    q = np.zeros((len(env.states), len(env.actions)))
    records = []
    epsilon = cfg.epsilon_start
    for episode in range(1, cfg.episodes + 1):
        state = env.reset()
        si = env.state_to_idx[state]
        ai = choose_action(q, si, epsilon, rng)
        total, success = 0.0, 0
        for step in range(1, cfg.max_steps_per_episode + 1):
            nxt, reward, done, _ = env.step(env.actions[ai])
            ni = env.state_to_idx[nxt]
            if done:
                target = reward
            else:
                next_ai = choose_action(q, ni, epsilon, rng)
                target = reward + cfg.gamma * q[ni, next_ai]
            q[si, ai] += cfg.alpha * (target - q[si, ai])
            total += reward
            if done:
                success = 1
                break
            state, si, ai = nxt, ni, next_ai
        epsilon = max(cfg.epsilon_min, epsilon * cfg.epsilon_decay)
        sse = value_sse(q, env, v_star) if v_star is not None and (
            episode == 1 or episode % cfg.sse_every == 0 or episode == cfg.episodes
        ) else float("nan")
        records.append(dict(algorithm="SARSA", seed=seed, episode=episode,
                            epsilon=epsilon, **{"return": total}, steps=step,
                            success=success, sse=sse))
    return q, records
