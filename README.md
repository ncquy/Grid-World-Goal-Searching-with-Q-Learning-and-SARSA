# Grid World Goal Searching: Q-learning vs. SARSA

A reproducible Python implementation for the course project.

## Environment and reward function

- Grid: 10 × 12; coordinates are zero-indexed `(row, column)`.
- Start: `(0, 0)`; Goal: `(9, 11)`.
- 25 obstacles form four horizontal walls with openings (defined in `config.py`).
- Actions: up, down, left, right; deterministic transitions.
- Entering a free cell: -1; entering Goal: +10 and terminate.
- Attempting to enter an obstacle or leave the grid: -5 and remain in the current state.
- Goal is terminal; its continuation value is 0.

## Install and run

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Activate the environment:

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install and run:

```bash
pip install -r requirements.txt
python main.py
```

Quick test run:

```bash
python main.py --episodes 300 --seeds 1
```

Run tests:

```bash
python -m pytest
```

## Files and generated outputs

- `config.py`: environment and experiment settings
- `environment.py`: Grid World transitions and reward function
- `q_learning.py`, `sarsa.py`: tabular algorithm implementations
- `theoretical_solution.py`: BFS distances, optimal V/Q tables, SSE
- `evaluation.py`: greedy evaluation and CSV writing
- `visualization.py`: report figures and theoretical tables
- `main.py`: experiment entry point

Generated files are saved to `results/` and `figures/`:
- theoretical V- and Q-tables
- training/evaluation CSV files
- learned Q-tables and greedy paths
- grid layout, learned paths, learning curves, and SSE plot

## Report workflow

1. Run the default experiment.
2. Use `results/summary_metrics.csv` and `results/training_metrics.csv` for measured results.
3. Insert the generated figures into the LaTeX Implementation section.
4. Use `results/theoretical_v_table.csv` and `results/theoretical_q_table.csv` for the theoretical solution.
5. Copy the exact reward function and hyperparameters into the report.

For a state whose shortest route takes `d` actions, with -1 for each non-goal move and +10 on entering Goal:

`V*(s) = -sum(gamma**k for k in range(d - 1)) + 10 * gamma**(d - 1)`

The terminal goal has `V*(goal) = 0`. The code computes the tables from the specified environment and gamma; do not manually substitute illustrative numbers for experimental results.

Evaluation uses a greedy policy with deterministic tie-breaking. SSE is computed over nonterminal traversable states as `sum((V*(s) - max_a Q(s,a))**2)`.
