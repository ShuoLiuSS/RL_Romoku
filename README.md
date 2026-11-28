# Reinforcement Learning for Gomoku

Course project for CS545 (Machine Learning) at Colorado State University, Fall 2024.

The project trains agents to play Gomoku (five in a row) on a 10×10 board. It
compares two approaches:

- **MCTS player (X):** Monte Carlo Tree Search guided by a policy network and a
  value network, in the style of AlphaZero.
- **Q-learning player (O):** a neural-network Q function with ε-greedy
  exploration, based on the CS545 two-player-game Q-learning method.

A negamax search player with alpha-beta pruning (`dfs.py`) is also included as a
rule-based opponent.

The `presentation/` folder holds the slides from the course presentation and the
training figures used in it.

## Repository layout

```
gomoku/
├── train.py              # training loop: TrainingConfig, TrainingStatistics, Trainer
├── mtcs.py               # MCTS: TreeNode, MCTS, MCTSPlayer
├── dfs.py                # negamax search with alpha-beta pruning
├── gomoku.py             # Board class (game rules, win detection, state planes)
├── utils.py              # board helpers, ε-greedy policy, self-play sample generation, plotting
├── move_probability.py   # shows the Q network's move probabilities on the board
├── neuralnetworks_A4.py  # NumPy neural network, extended with policy and value networks
├── optimizers.py         # SGD / Adam optimizers (CS545)
├── mlfuncs.py            # ML helper functions (CS545)
├── checkpoints/          # saved policy and value networks from the December 2024 runs
├── logs/                 # training logs
└── training_stats_*.npz  # win-rate traces
presentation/
├── Reinforcement_learning.odp
└── figures_train/
```

## Requirements

Python 3.9 or later.

```bash
pip install -r requirements.txt
```

## Running

```bash
cd gomoku
python train.py
```

The training settings are in the `TrainingConfig(...)` call at the bottom of
`train.py`: board size, number of trials, learning rates and MCTS parameters
(`c_puct`, `n_playout`, Dirichlet noise).

> **Warning:** `train.py` deletes the existing `checkpoints/` and `logs/`
> folders when it starts. To keep the included checkpoints, copy them somewhere
> else before you train.

To view the Q network's move probabilities on example positions:

```bash
python move_probability.py
```

## Results

The included checkpoints and logs come from short exploratory runs, which were
stopped early because of the course time limit. Over the first 30 trials the MCTS
player had not yet won a game against the Q-learning player (`logs/`,
`training_stats_20241215_2046.npz`). The networks are not trained to a strong level.
The presentation slides discuss the method and what was learned from these runs.

## Credits

- **CS545, Colorado State University (Prof. Chuck Anderson).**
  - `neuralnetworks_A4.py`, `optimizers.py` and `mlfuncs.py` are based on code
    provided for the course assignments. `neuralnetworks_A4.py` was extended here
    with the policy and value networks.
  - The Q-learning approach for two-player games (`epsilon_greedy`,
    `make_samples`, the `stack_sa` state-action input) follows the CS545 lecture
    notebooks on reinforcement learning.
- **[AlphaZero_Gomoku](https://github.com/junxiaosong/AlphaZero_Gomoku) by
  junxiaosong (MIT License).**
  - The `Board` class in `gomoku.py` and the win-detection logic in
    `utils.has_a_winner` are adapted from that project.
  - The tree structure in `mtcs.py` (`TreeNode`, PUCT selection) follows its MCTS
    design.

