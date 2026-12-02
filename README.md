# PSO and GA Optimization

Python implementation of Particle Swarm Optimization (PSO) and Genetic Algorithm (GA)
for [EVRP - write the full form and one line on the problem], developed as part of my M.Tech thesis.

## What this project does
- Solves [EVRP] using two metaheuristic algorithms: PSO and GA
- Compares both algorithms on the same problem instances
- Generates graphs of fitness, convergence and CPU time

## Files
- `pso_evrp.py` - PSO implementation
- `ga_evrp.py` - GA implementation
- `generate_dataset.py`, `batch_generate.py` - create problem instances
- `run_all_pso.py`, `run_iterations.py` - run PSO experiments
- `run_compare.py` - compare PSO vs GA
- `verify_pso.py` - verify PSO solutions
- `dataset.zip`, `instance1-4.json` - problem instances
- `*.png` - result graphs (fitness, convergence, CPU time)
- `*.csv` - result data

## Results
- [Which algorithm gave better final fitness: PSO / GA]
- [Which one was faster]
- See the `compare*.png` graphs for the full comparison.

## How to run
1. Install Python 3 and the required libraries (numpy, matplotlib, pandas)
2. Run `python run_compare.py` to compare PSO and GA
