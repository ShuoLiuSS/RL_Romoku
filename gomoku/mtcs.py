import numpy as np
import copy
from typing import Dict, List, Tuple, Optional
import math
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from utils import valid_actions, has_a_winner, next_state, other_player

def softmax(x):
    """Compute softmax values for each set of scores in x."""
    probs = np.exp(x - np.max(x))
    probs /= np.sum(probs)
    return probs

@dataclass
class MCTSConfig:
    """Configuration parameters for MCTS"""
    c_puct: float = 5.0  # Exploration constant
    n_playout: int = 1000  # Number of playouts per move
    n_threads: int = 4  # Number of parallel threads
    dirichlet_alpha: float = 0.3  # Dirichlet noise parameter
    dirichlet_epsilon: float = 0.25  # Noise mixing parameter
    virtual_loss: int = 3  # Virtual loss for parallel search
    min_visits: int = 1  # Minimum visits before expanding
    temperature_threshold: int = 30  # Move number where temperature changes

class TreeNode:
    """Node in the MCTS tree"""
    def __init__(self, parent: Optional['TreeNode'] = None, prior_p: float = 1.0):
        self.parent = parent
        self.children: Dict[int, 'TreeNode'] = {}
        self.n_visits = 0
        self.Q = 0  # Mean value
        self.P = prior_p  # Prior probability
        self.virtual_loss = 0
        self.is_expanded = False

    def select(self, c_puct: float) -> Tuple[int, 'TreeNode']:
        """Select action that maximizes Q + U"""
        total_sqrt = math.sqrt(max(self.n_visits, 1))
        
        # UCB1-tuned formula with virtual loss adjustment
        best_score = float('-inf')
        best_action = -1
        best_child = None

        for action, child in self.children.items():
            # Q value with virtual loss penalty
            q_value = child.Q
            if child.virtual_loss > 0:
                q_value -= 0.1 * child.virtual_loss

            # UCB score calculation
            u_value = c_puct * child.P * total_sqrt / (1 + child.n_visits + child.virtual_loss)
            score = q_value + u_value

            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        return best_action, best_child

    def expand(self, action_priors: List[Tuple[int, float]]):
        """Expand node with given action probabilities"""
        if self.is_expanded:
            return
        for action, prob in action_priors:
            if action not in self.children:
                self.children[action] = TreeNode(self, prob)
        self.is_expanded = True

    def update(self, value: float):
        """Update node statistics"""
        self.n_visits += 1
        # Use Welford's online algorithm for numerically stable mean calculation
        delta = value - self.Q
        self.Q += delta / self.n_visits

    def update_recursive(self, value: float):
        """Update all ancestors"""
        if self.parent:
            self.parent.update_recursive(-value)
        self.update(value)

    def add_virtual_loss(self):
        """Add virtual loss"""
        self.virtual_loss += 1

    def remove_virtual_loss(self):
        """Remove virtual loss"""
        self.virtual_loss = max(0, self.virtual_loss - 1)

class MCTS:
    """Monte Carlo Tree Search algorithm"""
    def __init__(self, policy_net, value_net, config: MCTSConfig):
        self.root = TreeNode(None, 1.0)
        self.policy_net = policy_net
        self.value_net = value_net
        self.config = config
        self.executor = ThreadPoolExecutor(max_workers=config.n_threads)
        self.position_cache = {}
        self.board_size = policy_net.board_size

    def debug_shapes(self, state, probs, value):
        #print(f"State shape: {state.shape}")
        #print(f"Policy output shape: {probs.shape}")
        #print(f"Value output: {value} (type: {type(value)})")
        pass


    def _playout(self, state, player: str):
        """Execute a single MCTS playout"""
        node = self.root
        path = [node]

        # Add virtual loss to all nodes in path
        for n in path:
            n.add_virtual_loss()

        try:
            # Selection phase - Select actions until reaching an unexpanded node
            while node.is_expanded:
                action, node = node.select(self.config.c_puct)
                state = next_state(state, action, player)
                player = other_player(player)
                path.append(node)

            # Prepare state for neural network input
            state_input = state.reshape(1, -1) if state.ndim == 1 else state
            available_moves = valid_actions(state)

            # Check for terminal state
            states_dict = {}
            for i in range(len(state)):
                if state[i] == 1:
                    states_dict[i] = 1
                elif state[i] == -1:
                    states_dict[i] = 2

            is_win, winner = has_a_winner(states_dict, self.board_size, self.board_size, available_moves)

            if bool(is_win):
                # Terminal state - game won
                value = 1.0 if winner == 1 and player == 'O' else -1.0
            elif len(available_moves) == 0:
                # Terminal state - draw
                value = 0.0
            else:
                # Non-terminal state - use neural networks
                position_hash = hash(state.tobytes())

                if position_hash in self.position_cache:
                    # Use cached probabilities
                    action_probs = self.position_cache[position_hash]
                else:
                    # Get policy predictions
                    probs = self.policy_net.predict(state_input)
                    if probs.shape[1] != self.board_size * self.board_size:
                        raise ValueError(f"Policy network output shape {probs.shape} doesn't match board size {self.board_size}")


                    # Process probabilities for available moves
                    valid_probs = np.zeros(len(available_moves))
                    for i, move in enumerate(available_moves):
                        valid_probs[i] = float(probs[0][move])

                    # Normalize probabilities
                    sum_probs = np.sum(valid_probs)
                    if sum_probs > 0:
                        valid_probs = valid_probs / sum_probs
                    else:
                        # Fallback to uniform distribution
                        valid_probs = np.ones(len(available_moves)) / len(available_moves)

                    # Create action probability pairs
                    action_probs = list(zip(available_moves, valid_probs))
                    self.position_cache[position_hash] = action_probs

                # Expand node with processed probabilities
                node.expand(action_probs)

                # Get value prediction
                value = self.value_net.predict(state_input)

            # Backup phase - Update statistics for all nodes in path
            for n in reversed(path):
                n.remove_virtual_loss()
                n.update_recursive(-value)
                value = -value

        except Exception as e:
            # Clean up virtual losses in case of error
            for n in path:
                n.remove_virtual_loss()
            raise e

        return

    def get_move_probs(self, state, temp=1e-3) -> Tuple[List[int], np.ndarray]:
        """Run playpouts and get move probabilities"""
        try:
            # Parallel playout execution
            futures = []
            for _ in range(self.config.n_playout):
                futures.append(self.executor.submit(self._playout, state.copy(), 'X'))

            # Wait for all playouts
            for future in futures:
                future.result()

            # Calculate move probabilities from visit counts
            if not self.root.children:
                # Fallback to uniform distribution if no children
                available = valid_actions(state)
                prob = 1.0 / len(available)
                return available, np.full(len(available), prob)

            visits = [(action, child.n_visits) for action, child in self.root.children.items()]
            actions, counts = zip(*visits)
            visits_prob = softmax(1.0/temp * np.log(np.array(counts) + 1e-10))
            
            return list(actions), np.array(visits_prob)
        
        except Exception as e:
            print(f"Error in get_move_probs: {e}")
            # Fallback to uniform distribution
            available = valid_actions(state)
            prob = 1.0 / len(available)
            return available, np.full(len(available), prob)


    def update_with_move(self, last_move):
        """Update root node to the child node corresponding to last_move"""
        if last_move in self.root.children:
            self.root = self.root.children[last_move]
            self.root.parent = None
        else:
            self.root = TreeNode(None, 1.0)

    def __del__(self):
        """Clean up resources"""
        if hasattr(self, 'executor'):
            self.executor.shutdown()

class MCTSPlayer:
    """AI Player using MCTS"""
    def __init__(self, policy_net, value_net, c_puct=5, n_playout=2000, is_selfplay=0):
        self.config = MCTSConfig(
            c_puct=c_puct,
            n_playout=n_playout,
            dirichlet_alpha=0.3 if is_selfplay else 0.0,
            dirichlet_epsilon=0.25 if is_selfplay else 0.0
        )
        self.mcts = MCTS(policy_net, value_net, self.config)
        self.is_selfplay = is_selfplay
        self.player = None

    def set_player_ind(self, p):
        """Set player index"""
        self.player = p

    def reset_player(self):
        """Reset player for new game"""
        self.mcts.update_with_move(-1)

    def get_action(self, state, temp=1e-3, return_prob=0):
        """Get AI action"""
        sensible_moves = valid_actions(state)
        if len(sensible_moves) == 0:  # Changed from 'if not sensible_moves:'
            print("WARNING: the board is full")
            return -1

        # Get move probabilities
        move_probs = np.zeros(len(state))
        acts, probs = self.mcts.get_move_probs(state, temp)
        move_probs[list(acts)] = probs

        if self.is_selfplay:
            # Add Dirichlet noise for exploration in self-play training
            noise = np.random.dirichlet(
                [self.config.dirichlet_alpha] * len(probs))
            move = np.random.choice(
                acts,
                p=(1-self.config.dirichlet_epsilon) * probs + 
                  self.config.dirichlet_epsilon * noise
            )
            # Update the root node and reuse the search tree
            self.mcts.update_with_move(move)
        else:
            # Deterministic choice in evaluation
            move = acts[np.argmax(probs)]
            # Reset the root node
            self.mcts.update_with_move(-1)

        if return_prob:
            return move, move_probs
        else:
            return move

    def __del__(self):
        """Clean up resources"""
        if hasattr(self, 'mcts'):
            del self.mcts
