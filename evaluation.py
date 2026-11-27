import csv
import numpy as np

def evaluate_policy(env, q, max_steps=300):
    state = env.reset()
    path = [state]
    total = 0.0
    for step in range(1, max_steps + 1):
        ai = int(np.argmax(q[env.state_to_idx[state]]))
        nxt, reward, done, _ = env.step(env.actions[ai])
        path.append(nxt)
        total += reward
        state = nxt
        if done:
            return dict(success=1, steps=step, **{"return": total}, path=path)
    return dict(success=0, steps=max_steps, **{"return": total}, path=path)

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
