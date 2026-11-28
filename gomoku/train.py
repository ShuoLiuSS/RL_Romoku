from IPython.display import display, clear_output
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from pathlib import Path
import json
from tqdm import tqdm
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional
from neuralnetworks_A4 import create_dual_network
from utils import *
from mtcs import MCTSPlayer, MCTSConfig
from dfs import DFSPlayer

@dataclass
class TrainingConfig:
    """Configuration for training parameters"""
    board_size: int = 10  # Default is 5, but you want 10
    gamma: float = 0.8
    n_trials: int = 1000  # Default is 1000, but you want 2000
    n_epochs: int = 5
    learning_rate: float = 0.01
    final_epsilon: float = 0.01
    batch_size: int = 32  # Default is -1, but you want 32
    save_interval: int = 100
    log_interval: int = 10  # Default is 20, but you want 10
    policy_lr: float = 0.0001  
    value_lr: float = 0.0001   
    
    # MCTS specific configurations
    mcts_config: Dict = None
    
    def __post_init__(self):
        if self.mcts_config is None:
            self.mcts_config = {
                'c_puct': 5.0,
                'n_playout': 2000,
                'n_threads': 4,
                'is_selfplay': 0,
                'dirichlet_alpha': 0.3,
                'dirichlet_epsilon': 0.25
            }
        
        # Calculate epsilon decay
        self.epsilon_decay = np.exp(np.log(self.final_epsilon) / self.n_trials)

class TrainingStatistics:
    """Track and visualize training statistics"""
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.reset()
        
    def reset(self):
        self.outcomes = []
        self.epsilon_trace = []
        self.mcts_stats = {
            'avg_depth': [],
            'win_rates': [],
            'exploration_rates': []
        }

    def save_win_rates(self, filename='win_rates.npz'):
        """Save trial numbers and corresponding win rates to a file."""
        trials = np.arange(len(self.mcts_stats['win_rates']))
        win_rates = np.array(self.mcts_stats['win_rates'])
        np.savez(filename, 
                trials=trials, 
                win_rates=win_rates)
        print(f"Win rates saved to {filename}")
        
    def update(self, outcome: float, epsilon: float, mcts_player: Optional[MCTSPlayer] = None):
        self.outcomes.append(outcome)
        self.epsilon_trace.append(epsilon)
        
        if mcts_player:
            # Collect MCTS specific statistics
            recent_outcomes = np.array(self.outcomes[-20:])
            win_rate = len(np.where(recent_outcomes == 1)[0])/len(recent_outcomes)
            
            self.mcts_stats['win_rates'].append(win_rate)
            self.mcts_stats['exploration_rates'].append(mcts_player.mcts.config.c_puct)
            
    def plot_status(self, trial: int):
        """Plot current training status"""
        if trial == 0:
            return
            
        plt.figure(figsize=(15, 12))
        
        # Plot 1: Outcomes over time
        plt.subplot(4, 1, 1)
        n_per = 10
        n_bins = (trial + 1) // n_per
        if n_bins > 0:
            outcome_rows = np.array(self.outcomes[:n_per * n_bins]).reshape((-1, n_per))
            avgs = np.mean(outcome_rows, axis=1)
            xs = np.linspace(n_per, n_per * n_bins, len(avgs))
            plt.plot(xs, avgs)
            plt.ylim(-1.1, 1.1)
            plt.xlabel('Games')
            plt.ylabel('Mean of Outcomes')
            plt.title(f'Training Progress - Trial {trial+1}/{self.config.n_trials}')
            
        # Plot 2: Win/Loss/Draw distribution
        plt.subplot(4, 1, 2)
        if n_bins > 0:
            plt.plot(xs, np.sum(outcome_rows == -1, axis=1), 'r-', label='Losses')
            plt.plot(xs, np.sum(outcome_rows == 0, axis=1), 'b-', label='Draws')
            plt.plot(xs, np.sum(outcome_rows == 1, axis=1), 'g-', label='Wins')
            plt.legend(loc='center right')
            plt.ylabel(f'Games per {n_per} Trials')
            
        # Plot 3: Epsilon decay
        plt.subplot(4, 1, 3)
        plt.plot(self.epsilon_trace)
        plt.ylabel('Epsilon')
        
        # Plot 4: MCTS statistics if available
        if self.mcts_stats['win_rates']:
            plt.subplot(4, 1, 4)
            plt.plot(self.mcts_stats['win_rates'], 'g-', label='Win Rate')
            plt.plot(self.mcts_stats['exploration_rates'], 'b-', label='Exploration Rate')
            plt.legend()
            plt.ylabel('MCTS Metrics')
            
        plt.tight_layout()
        clear_output(wait=True)
        display(plt.gcf())
        plt.close()

class Trainer:
    """Main training loop implementation"""
    def __init__(self, config: TrainingConfig, checkpoint_path=None):
        self.config = config
        self.stats = TrainingStatistics(config)
        self.setup_logging()
        self.checkpoint_path = checkpoint_path
        self.value_distributions = []

    def monitor_value_distribution(self, value_nets: Dict):
        """Monitor value predictions distribution"""
        value_samples = {'X': [], 'O': []}
        initial_states = np.array([initial_state(self.config.board_size) for _ in range(100)])
        
        for player in ['X', 'O']:
            values = []
            for state in initial_states:
                # Use predict for ValueNetwork and use() for Q-network
                if hasattr(value_nets[player], 'predict'):
                    value = value_nets[player].predict(state.reshape(1, -1))
                else:
                    # For Q-network, we'll evaluate all possible actions and take max
                    valid_moves = valid_actions(state)
                    q_values = []
                    for move in valid_moves:
                        sa_pair = stack_sa(state, move)
                        q_value = value_nets[player].use(sa_pair)
                        q_values.append(q_value)
                    value = max(q_values) if q_values else 0
                    
                values.append(value)
            
            values = np.array(values)
            stats = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
            
            logging.info(f"\nValue Distribution Statistics for {player}:")
            logging.info(f"Mean: {stats['mean']:.4f}")
            logging.info(f"Std: {stats['std']:.4f}")
            logging.info(f"Min: {stats['min']:.4f}")
            logging.info(f"Max: {stats['max']:.4f}")
            
            self.value_distributions.append(stats)


    def load_from_checkpoint(self, Qnets):
        """Load weights from checkpoint into networks"""
        if self.checkpoint_path:
            weights, saved_config = load_checkpoint(self.checkpoint_path)
            # Update networks with saved weights
            Qnets['O'].all_weights[:] = weights
            # Optionally update config from checkpoint
            self.config.__dict__.update(saved_config)
            logging.info(f"Loaded checkpoint from {self.checkpoint_path}")
        
    def setup_logging(self):
        """Setup logging configuration"""
        log_dir = Path('logs')
        log_dir.mkdir(exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / f'training_{datetime.now():%Y%m%d_%H%M}.log'),
                logging.StreamHandler()
            ]
        )
        
    def create_player(self, policy_net, value_net, player_type=''):
        """Create AI player based on type"""
        if player_type == 'mcts':
            return MCTSPlayer(
                policy_net=policy_net,
                value_net=value_net,
                c_puct=self.config.mcts_config['c_puct'],
                n_playout=self.config.mcts_config['n_playout'],
                is_selfplay=self.config.mcts_config['is_selfplay']
            )
        elif player_type == 'dfs':
            return DFSPlayer(self.config.board_size)
        return None


    def train(self, policy_nets: Dict, value_nets: Dict, type_player_x=''):
        """Main training loop"""
        epsilon = 1.0
        player_x = self.create_player(policy_nets['X'], value_nets['X'], type_player_x)
        
        logging.info(f"Starting training with configuration: {self.config}")
        
        try:
            for trial in tqdm(range(self.config.n_trials)):
                # Make samples from gameplay
                samples = make_samples(type_player_x, player_x, policy_nets, value_nets,
                                    self.config.board_size, epsilon)
                
                # Add monitoring every N trials
                if trial % self.config.log_interval == 0:
                    self.monitor_value_distribution(value_nets)
                    self._log_progress(trial)
                    self.stats.plot_status(trial)
                    
                # Train both players
                for player in ['X', 'O']:
                    if player == 'X':
                        states = samples['states'][::2]  # Even indices
                        policy_targets = samples['policies'][::2]
                        value_targets = samples['values'][::2]
                    else:
                        states = samples['states'][1::2]  # Odd indices
                        policy_targets = samples['policies'][1::2]
                        value_targets = samples['values'][1::2]
                    
                    # Train policy network
                    policy_nets[player].train(states, policy_targets, 
                                        self.config.n_epochs,
                                        method='adam',
                                        learning_rate=self.config.policy_lr,
                                        batch_size=self.config.batch_size,
                                        verbose=False)
                    
                    # Train value network
                    value_nets[player].train(states, value_targets,
                                        self.config.n_epochs,
                                        method='adam',
                                        learning_rate=self.config.value_lr,
                                        batch_size=self.config.batch_size,
                                        verbose=False)
                
                # Update statistics
                n_moves = len(samples['states'])
                final_value = samples['values'][-1].item()  # Get scalar value
                outcome = final_value if n_moves % 2 == 0 else -final_value
                self.stats.update(outcome, epsilon, player_x if type_player_x == 'mcts' else None)
                
                
                # Adjust MCTS parameters if using MCTS
                if type_player_x == 'mcts' and trial % self.config.log_interval == 0:
                    self._adjust_mcts_parameters(player_x, trial)
                
                # Decay epsilon
                epsilon *= self.config.epsilon_decay
                
                # Periodic logging and visualization
                if trial % self.config.log_interval == 0:
                    self._log_progress(trial)
                    self.stats.plot_status(trial)
                
                # Save checkpoints and progress
                if (trial + 1) % self.config.save_interval == 0:
                    self._save_checkpoint(trial, Qnets)
                    self.save_training_progress()  # Added this line
                    
        except KeyboardInterrupt:
            logging.info("Training interrupted by user")
            self.save_training_progress()  # Added this line
            
        except Exception as e:
            logging.error(f"Error during training: {str(e)}", exc_info=True)
            self.save_training_progress()
            raise
            
        finally:
        # Final save - save both policy and value networks
            self._save_checkpoint('final', policy_nets, prefix='policy')
            self._save_checkpoint('final', value_nets, prefix='value')
            self.save_training_progress()
            
        return policy_nets, value_nets

    def _adjust_mcts_parameters(self, player: MCTSPlayer, trial: int):
        """Adjust MCTS parameters based on performance"""
        win_rate = self.stats.mcts_stats['win_rates'][-1]
        
        # Adjust number of playouts
        player.mcts.config.n_playout = min(
            5000,  # max playouts
            self.config.mcts_config['n_playout'] + trial // 100 * 100
        )
        
        # Adjust exploration based on win rate
        if win_rate > 0.7:
            player.mcts.config.c_puct *= 1.1  # Increase exploration
        elif win_rate < 0.3:
            player.mcts.config.c_puct *= 0.9  # Decrease exploration
            
        # Periodically reset MCTS tree to manage memory
        if trial % 50 == 0:
            player.reset_player()

    def _log_progress(self, trial: int):
        """Log training progress"""
        recent_outcomes = np.array(self.stats.outcomes[-20:])
        win_rate = len(np.where(recent_outcomes == 1)[0])/20
        logging.info(f"Trial {trial}: Win Rate = {win_rate:.2f}")

    def _save_checkpoint(self, trial, nets: Dict, prefix=''):
        """Save training checkpoint"""
        checkpoint_dir = Path('checkpoints')
        checkpoint_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        for player, net in nets.items():
            filename = checkpoint_dir / f'{prefix}_net_{player}_trial_{trial}_{timestamp}.npz'
            np.savez(
                filename,
                weights=net.all_weights,
                config=self.config.__dict__
            )
            logging.info(f"Saved checkpoint to {filename}")

    def save_training_progress(self):
        """Save training progress including win rates"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        filename = f'training_stats_{timestamp}.npz'
        self.stats.save_win_rates(filename)

# Example usage
# In train.py, modify the neural network initialization:

if __name__ == "__main__":
    import shutil
    
    # Remove old checkpoints directory
    checkpoint_dir = Path('checkpoints')
    if checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)
    
    # Remove old logs directory
    log_dir = Path('logs')
    if log_dir.exists():
        shutil.rmtree(log_dir)
        
    # Initialize neural networks
    board_size = 10
    
    # Create specialized networks for MCTS player (X)
    policy_net_x, value_net_x = create_dual_network(board_size)
    
    # Create regular Q-network for player O
    n_inputs = board_size * board_size + 1  # state + action
    n_hidden = 256
    layers = [n_hidden, n_hidden//2]
    Qnet_o = nn.NeuralNetwork(n_inputs, layers, 1)
    
    # Create wrapper for Q-network to add predict method
    class QNetworkWrapper:
        def __init__(self, qnet):
            self.qnet = qnet
        
        def predict(self, state):
            # For Q-network evaluation, consider all possible actions
            valid_moves = valid_actions(state[0])
            if not valid_moves:
                return 0.0
            q_values = []
            for move in valid_moves:
                sa_pair = stack_sa(state[0], move)
                q_value = self.qnet.use(sa_pair)
                q_values.append(q_value)
            return max(q_values)
        
        def use(self, x):
            return self.qnet.use(x)
    
    # Wrap the Q-network
    wrapped_qnet = QNetworkWrapper(Qnet_o)
    
    # Store networks in dictionaries
    policy_nets = {'X': policy_net_x, 'O': Qnet_o}  # O uses Q-network
    value_nets = {'X': value_net_x, 'O': wrapped_qnet}  # O uses wrapped Q-network
    
    # Setup standardization for MCTS player (X)
    policy_means = [0] * (board_size * board_size)
    policy_stds = [1] * (board_size * board_size)
    setup_standardization(policy_net_x, policy_means, policy_stds, policy_means, policy_stds)
    setup_standardization(value_net_x, policy_means, policy_stds, [0], [1])
    
    # Setup standardization for Q-learning player
    setup_standardization(Qnet_o, [0] * n_inputs, [1] * n_inputs, [0], [1])
    
    # Training configuration
    config = TrainingConfig(
        board_size=10,
        n_trials=1000,
        n_epochs=5,
        policy_lr=0.0001,
        value_lr=0.0001,
        learning_rate=0.001,
        batch_size=32,
        log_interval=10,
        save_interval=100,
        mcts_config={
            'c_puct': 2.0,
            'n_playout': 1000,
            'n_threads': 4,
            'is_selfplay': 0,
            'dirichlet_alpha': 0.1,
            'dirichlet_epsilon': 0.15
        }
    )
    
    trainer = Trainer(config)
    trained_policy_nets, trained_value_nets = trainer.train(policy_nets, value_nets, type_player_x='mcts')