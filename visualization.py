import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from config import ACTIONS

def draw_grid(ax, env, path=None):
    path_set = set(path or [])
    ax.set_xlim(0, env.cols); ax.set_ylim(0, env.rows); ax.set_aspect("equal"); ax.invert_yaxis()
    for r in range(env.rows):
        for c in range(env.cols):
            s = (r, c)
            color = "#374151" if s in env.obstacles else "white"
            if s in path_set and s not in (env.start, env.goal): color = "#D1FAE5"
            if s == env.start: color = "#0D9488"
            if s == env.goal: color = "#2563EB"
            ax.add_patch(Rectangle((c,r),1,1,facecolor=color,edgecolor="#9CA3AF",linewidth=.7))
            if s == env.start: ax.text(c+.5,r+.5,"S",ha="center",va="center",color="white",weight="bold")
            if s == env.goal: ax.text(c+.5,r+.5,"G",ha="center",va="center",color="white",weight="bold")
    ax.set_xticks([i+.5 for i in range(env.cols)]); ax.set_xticklabels(range(env.cols))
    ax.set_yticks([i+.5 for i in range(env.rows)]); ax.set_yticklabels(range(env.rows))

def plot_grid(env, output_path):
    fig, ax = plt.subplots(figsize=(10,7)); draw_grid(ax, env)
    ax.set_xlabel("Column (c)"); ax.set_ylabel("Row (r)"); ax.set_title("Grid World (10 × 12)")
    fig.tight_layout(); fig.savefig(output_path,dpi=220,bbox_inches="tight"); plt.close(fig)

def plot_paths(env, bfs_path, learned_paths, output_path):
    fig, axes = plt.subplots(1,3,figsize=(16,5))
    data = [(bfs_path,"BFS shortest path"),(learned_paths["Q-learning"],"Q-learning greedy path"),
            (learned_paths["SARSA"],"SARSA greedy path")]
    for ax,(path,title) in zip(axes,data):
        draw_grid(ax,env,path)
        if path: ax.plot([c+.5 for r,c in path],[r+.5 for r,c in path],color="#DC2626",linewidth=1.8)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    fig.tight_layout(); fig.savefig(output_path,dpi=220,bbox_inches="tight"); plt.close(fig)

def moving_average(x, window):
    x=np.asarray(x,dtype=float)
    return np.convolve(x,np.ones(window)/window,mode="valid") if len(x)>=window else x

def plot_training_curves(records, window, outdir):
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for algo in ("Q-learning","SARSA"):
        subset=[r for r in records if r["algorithm"]==algo]
        episodes=sorted(set(r["episode"] for r in subset))
        rets=[np.mean([r["return"] for r in subset if r["episode"]==ep]) for ep in episodes]
        steps=[np.mean([r["steps"] for r in subset if r["episode"]==ep]) for ep in episodes]
        axes[0].plot(moving_average(rets,window),label=algo)
        axes[1].plot(moving_average(steps,window),label=algo)
    axes[0].set(title="Episode return (moving average)",xlabel="Episode",ylabel="Return")
    axes[1].set(title="Steps per episode (moving average)",xlabel="Episode",ylabel="Steps")
    for ax in axes: ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(outdir/"learning_curves.png",dpi=220); plt.close(fig)

def plot_sse(records,outdir):
    fig,ax=plt.subplots(figsize=(8,4.5))
    for algo in ("Q-learning","SARSA"):
        subset=[r for r in records if r["algorithm"]==algo and np.isfinite(r["sse"])]
        by_ep={}
        for r in subset: by_ep.setdefault(r["episode"],[]).append(r["sse"])
        xs=sorted(by_ep); ax.plot(xs,[np.mean(by_ep[x]) for x in xs],label=algo)
    ax.set(title="Value-estimation SSE",xlabel="Episode",ylabel="SSE"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(outdir/"value_sse.png",dpi=220); plt.close(fig)

def write_value_tables(env,v_star,q_star,outdir):
    with (outdir/"theoretical_v_table.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["row"]+list(range(env.cols)))
        for r in range(env.rows):
            w.writerow([r]+["OBSTACLE" if (r,c) in env.obstacles else round(v_star[(r,c)],6) for c in range(env.cols)])
    with (outdir/"theoretical_q_table.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["row","col"]+list(ACTIONS))
        for s in env.states: w.writerow([*s]+[round(q_star[(s,a)],6) for a in ACTIONS])

def write_learned_q_tables(tables,env,outdir):
    with (outdir/"learned_q_tables.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["algorithm","seed","row","col"]+list(ACTIONS))
        for algo,seed,q in tables:
            for s in env.states: w.writerow([algo,seed,*s]+[round(float(x),6) for x in q[env.state_to_idx[s]]])
