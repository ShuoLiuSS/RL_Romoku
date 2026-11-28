import numpy as np
from utils import stack_sa, valid_actions, move_to_location, initial_state

def get_move_probabilities(state, Qnet, board_size, use_softmax=True):
    """
    Calculate probability distribution over all valid moves for a given board state.
    
    Parameters:
    -----------
    state : np.array
        Current board state (1D array of -1, 0, 1 representing O, empty, X)
    Qnet : NeuralNetwork
        Trained neural network for move evaluation
    board_size : int
        Size of the Gomoku board
    use_softmax : bool
        If True, convert Q-values to probabilities using softmax
        If False, normalize Q-values directly
        
    Returns:
    --------
    moves : list of tuples
        List of (row, col) coordinates for valid moves
    probs : np.array
        Corresponding probabilities for each move
    visual_board : np.array
        2D array showing probabilities in board format (for visualization)
    """
    # Get valid moves
    available_actions = valid_actions(state)
    
    if len(available_actions) == 0:
        return [], np.array([]), np.zeros((board_size, board_size))
    
    # Get Q-values for all valid moves
    q_values = np.array([Qnet.use(stack_sa(state, a)) for a in available_actions])
    q_values = q_values.flatten()  # Ensure 1D array
    
    # Convert to probabilities
    if use_softmax:
        # Softmax with temperature=1
        exp_q = np.exp(q_values - np.max(q_values))  # Subtract max for numerical stability
        probs = exp_q / exp_q.sum()
    else:
        # Min-max normalization
        q_min, q_max = q_values.min(), q_values.max()
        if q_min == q_max:
            probs = np.ones_like(q_values) / len(q_values)
        else:
            probs = (q_values - q_min) / (q_max - q_min)
            probs = probs / probs.sum()  # Normalize to sum to 1
    
    # Convert moves to (row, col) format
    moves = [move_to_location(a, board_size) for a in available_actions]
    
    # Create visualization board
    visual_board = np.zeros((board_size, board_size))
    for move, prob in zip(moves, probs):
        visual_board[move[0], move[1]] = prob
        
    return moves, probs, visual_board

def print_move_probabilities(state, moves, probs, board_size):
    """
    Print the board state with move probabilities in a more readable format.
    """
    # Print column numbers with proper spacing
    print("\n    ", end="")
    for i in range(board_size):
        print(f"{i:2d}   ", end="")
    print("\n" + "   " + "─" * (board_size * 4 + 1))  # Top border
    
    # Print rows with row numbers and probabilities
    for i in range(board_size):
        print(f"{i:2d} │", end=" ")  # Row number with vertical border
        for j in range(board_size):
            pos = i * board_size + j
            if state[pos] == 1:
                print(" X  ", end="")
            elif state[pos] == -1:
                print(" O  ", end="")
            else:
                try:
                    idx = moves.index([i, j])
                    prob = probs[idx]
                    # Format probability as percentage
                    print(f"{prob*100:2.0f}% ", end="")
                except ValueError:
                    print(" ·  ", end="")
        print("│")  # Right border
    
    # Print bottom border
    print("   " + "─" * (board_size * 4 + 1))

# Example usage if run directly
if __name__ == "__main__":
    from utils import initial_state, load_checkpoint
    import neuralnetworks_A4 as nn
    
    # Load a trained network (either X or O network)
    checkpoint_path = 'checkpoints/Qnet_O_trial_99_20241214_0444.npz'
    weights, saved_config = load_checkpoint(checkpoint_path)
    
    # Create a network with same architecture
    board_size = saved_config['board_size']
    n_inputs = board_size**2 + 1
    n_hidden = 128
    layers = [n_hidden, n_hidden//2]
    Qnet = nn.NeuralNetwork(n_inputs, layers, 1)
    
    # Load the weights
    Qnet.all_weights[:] = weights
    
    # Test Case 1: Empty board
    print("\nTest Case 1: Empty board")
    state = initial_state(board_size)
    moves, probs, visual = get_move_probabilities(state, Qnet, board_size)
    print_move_probabilities(state, moves, probs, board_size)
    
    # Test Case 2: Board with center piece
    print("\nTest Case 2: Board with X in center")
    state = initial_state(board_size)
    center = board_size // 2
    state[center * board_size + center] = 1  # Place X in center
    moves, probs, visual = get_move_probabilities(state, Qnet, board_size)
    print_move_probabilities(state, moves, probs, board_size)
    
    # Test Case 3: Board with multiple pieces
    print("\nTest Case 3: Board with multiple pieces")
    state = initial_state(board_size)
    # Place some pieces to create an interesting position
    # X pieces
    state[center * board_size + center] = 1  # Center
    state[(center-1) * board_size + center] = 1  # Above center
    # O pieces
    state[center * board_size + (center+1)] = -1  # Right of center
    state[(center-1) * board_size + (center+1)] = -1  # Above right of center
    moves, probs, visual = get_move_probabilities(state, Qnet, board_size)
    print_move_probabilities(state, moves, probs, board_size)
    
    # Test Case 4: Board with nearly winning position
    print("\nTest Case 4: Board with potential winning move")
    state = initial_state(board_size)
    # Create a position where X has 3 in a row
    state[0] = 1  # X at (0,0)
    state[1] = 1  # X at (0,1)
    state[2] = 1  # X at (0,2)
    state[board_size] = -1  # O at (1,0)
    state[board_size + 1] = -1  # O at (1,1)
    moves, probs, visual = get_move_probabilities(state, Qnet, board_size)
    print_move_probabilities(state, moves, probs, board_size)
    
