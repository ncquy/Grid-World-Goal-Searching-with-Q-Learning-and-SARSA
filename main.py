import argparse
from pathlib import Path
import numpy as np
from config import ExperimentConfig, ACTION_DELTAS
from environment import GridWorld
from q_learning import train_q_learning
from sarsa import train_sarsa
from theoretical_solution import theoretical_tables
from evaluation import evaluate_policy, write_csv
from visualization import plot_grid, plot_paths, plot_training_curves, plot_sse, write_value_tables, write_learned_q_tables

def bfs_path(env, distances):
    path=[env.start]; state=env.start
    while state != env.goal:
        for action in env.actions:
            dr,dc=ACTION_DELTAS[action]; nxt=(state[0]+dr,state[1]+dc)
            if env.in_bounds(nxt) and nxt not in env.obstacles and distances.get(nxt)==distances[state]-1:
                state=nxt; path.append(state); break
        else: raise RuntimeError("Could not reconstruct BFS path")
    return path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--episodes",type=int,default=None); p.add_argument("--seeds",type=int,default=None)
    p.add_argument("--seed-start",type=int,default=None); args=p.parse_args()
    cfg=ExperimentConfig()
    if args.episodes is not None: cfg.episodes=args.episodes
    if args.seeds is not None: cfg.seeds=args.seeds
    if args.seed_start is not None: cfg.seed_start=args.seed_start

    root=Path(__file__).resolve().parent
    out=root/"results"; figs=root/"figures"; out.mkdir(exist_ok=True); figs.mkdir(exist_ok=True)
    env=GridWorld()
    distances,v_star,q_star=theoretical_tables(env,cfg.gamma)
    shortest=bfs_path(env,distances)
    write_value_tables(env,v_star,q_star,out); plot_grid(env,figs/"grid_world.png")

    records=[]; evaluations=[]; learned_tables=[]; learned_paths={}
    for seed in range(cfg.seed_start,cfg.seed_start+cfg.seeds):
        for name,trainer in [("Q-learning",train_q_learning),("SARSA",train_sarsa)]:
            q,run_records=trainer(env,cfg,seed,v_star); records.extend(run_records)
            learned_tables.append((name,seed,q))
            result=evaluate_policy(env,q,cfg.evaluation_max_steps)
            evaluations.append({"algorithm":name,"seed":seed,"success":result["success"],
                "steps":result["steps"],"return":result["return"]})
            if seed==cfg.seed_start: learned_paths[name]=result["path"]

    write_csv(out/"training_metrics.csv",records); write_csv(out/"evaluation_by_seed.csv",evaluations)
    write_learned_q_tables(learned_tables,env,out)
    write_csv(out/"greedy_paths.csv",[{"algorithm":a,"step":i,"row":s[0],"col":s[1]}
        for a,path in learned_paths.items() for i,s in enumerate(path)])
    summary=[]
    for name in ("Q-learning","SARSA"):
        rows=[r for r in evaluations if r["algorithm"]==name]
        summary.append({"algorithm":name,"success_rate_percent":100*np.mean([r["success"] for r in rows]),
            "mean_steps":np.mean([r["steps"] for r in rows]),"mean_return":np.mean([r["return"] for r in rows]),
            "seeds":len(rows)})
    write_csv(out/"summary_metrics.csv",summary)
    plot_training_curves(records,cfg.moving_average_window,figs); plot_sse(records,figs)
    plot_paths(env,shortest,learned_paths,figs/"learned_paths.png")

    print(env.render_ascii())
    print(f"Traversable states: {len(env.states)}; obstacles: {len(env.obstacles)}")
    print(f"BFS shortest path: {len(shortest)-1} actions")
    for row in summary: print(row)
    print(f"Outputs: {out} and {figs}")

if __name__=="__main__": main()
