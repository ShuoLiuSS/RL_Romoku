import neuralnetworks_A4 as nn
import numpy as np
from gomoku import Board
import matplotlib.pyplot as plt

def initial_state(board_size):
    return np.array([0] * board_size**2)

def next_state(s, a, marker):  # s is a board, and a is an index into the cells of the board, marker is 1 or -1
    s = s.copy()
    s[a] = 1 if marker == 'X' else -1
    return s

def reinforcement(s, board_size):
    # if won('X', s):
    #     return 1
    # if won('O', s):
    #     return -1
    available = valid_actions(s)
    states = {}
    for i in range(len(s)):
        if s[i] == 1:
            states[i] = 1
        elif s[i] == -1:
            states[i] = 2           
    is_win, winner = has_a_winner(states, board_size, board_size, available)
    if winner == 1:
        return 1
    elif winner == 2:
        return -1
    else:
        return 0


def has_a_winner(states, width, height, available, n_in_row=5):
    # check whether there is a winner
    # all occupied positions on the board
    moved = set(range(width*height)) - set(available)
    if len(moved) < n_in_row + 2:
        return False, -1

    # loop over the occupied positions
    for m in moved:
        h = m // width
        w = m % width  # coordinates of the stone
        player = states[m]  # player who owns this stone

        # check every winning direction
        # five in a row horizontally
        if w in range(width-n_in_row+1) and \
            len(set(states.get(i, -1) for i in range(m, m+n_in_row))) == 1:
            return True, player

        # five in a row vertically
        if h in range(height-n_in_row+1) and \
            len(set(states.get(i, -1) for i in range(m, m+n_in_row*width, width))) == 1:
            return True, player

        # five in a row diagonally, top-left to bottom-right
        if w in range(width-n_in_row+1) and h in range(height-n_in_row+1) and \
            len(set(states.get(i, -1) for i in range(m, m+n_in_row*(width+1), width+1))) == 1:
            return True, player

        if w in range(n_in_row-1, width) and h in range(height-n_in_row+1) and \
            len(set(states.get(i, -1) for i in range(m, m+n_in_row*(width-1), width-1))) == 1:
            return True, player

    return False, -1

def won(player, s):
    marker = 1 if player == 'X' else -1
    combos = np.array((0,1,2, 3,4,5, 6,7,8, 0,3,6, 1,4,7, 2,5,8, 0,4,8, 2,4,6))
    return np.any(np.all(marker == s[combos].reshape((-1, 3)), axis=1))

def draw(s):
    return np.all(s != 0)

def valid_actions(state):
    return np.where(state == 0)[0]

def stack_sa(s, a):
    return np.hstack((s, a)).reshape(1, -1)

def other_player(player):
    return 'X' if player == 'O' else 'O'

def epsilon_greedy(Qnet, state, epsilon):
    
    actions = valid_actions(state)
    
    if np.random.uniform() < epsilon:
        # Random Move
        action = np.random.choice(actions)
        
    else:
        # Greedy Move
        np.random.shuffle(actions)
        Qs = np.array([Qnet.use(stack_sa(state, a)) for a in actions])
        action = actions[np.argmax(Qs)]
        
    return action

def make_samples(type_player_x, player_x, policy_nets, value_nets, board_size, epsilon):
    '''Run one game with MCTS (using policy/value nets) vs Q-learning'''
    states = []
    policies = []
    values = []

    s = initial_state(board_size)
    player = 'X'
    expected_size = board_size * board_size

    while True:
        if s.ndim == 1:
            s_reshaped = s.reshape(1, -1)
        else:
            s_reshaped = s
            
        states.append(s)
        
        try:
            if player == 'X':
                if type_player_x == 'mcts':
                    # MCTS player (using policy and value nets)
                    move, move_probs = player_x.get_action(s, temp=1.0, return_prob=True)
                    if move_probs.shape[0] != board_size * board_size:
                        raise ValueError(f"Policy shape {move_probs.shape} doesn't match expected shape {(board_size * board_size,)}")
                    policy = np.zeros(expected_size)
                    policy[:len(move_probs)] = move_probs
                    policies.append(policy)
            else:
                # Player O - Q-learning with epsilon-greedy
                valid_moves = valid_actions(s)
                if np.random.uniform() < epsilon:
                    move = np.random.choice(valid_moves)
                else:
                    # Q-learning value estimation for each valid move
                    q_values = []
                    for valid_move in valid_moves:
                        sa_pair = stack_sa(s, valid_move)
                        q_value = policy_nets[player].use(sa_pair)  # Using policy_net as Q-network
                        q_values.append(q_value)
                    move = valid_moves[np.argmax(q_values)]
                
                # Create uniform policy for Q-learning moves (since it doesn't use policy)
                policy = np.zeros(expected_size)
                policy[valid_moves] = 1.0 / len(valid_moves)
                policies.append(policy)
            
            # Make move and get new state
            s_next = next_state(s, move, player)
            
            # Get value prediction (for MCTS) or Q-value (for Q-learning)
            if player == 'X':
                value = value_nets[player].predict(s_reshaped)
            else:
                sa_pair = stack_sa(s, move)
                value = policy_nets[player].use(sa_pair)  # Using Q-value directly
            value = float(value.item() if hasattr(value, 'item') else value[0])
            values.append(value)
            
            # Check for game end
            available = valid_actions(s_next)
            states_dict = {}
            for i in range(len(s_next)):
                if s_next[i] == 1:
                    states_dict[i] = 1
                elif s_next[i] == -1:
                    states_dict[i] = 2
                    
            is_win, winner = has_a_winner(states_dict, board_size, board_size, available)
            if is_win or len(available) == 0:
                break
                
            s = s_next
            player = other_player(player)
            
        except Exception as e:
            print(f"Error in game loop: {str(e)}")
            break

    # Convert lists to numpy arrays with proper shapes
    states = np.array(states)
    policies = np.array(policies)
    values = np.array(values, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
        
    # Validate shapes
    assert states.shape[1] == expected_size, f"States shape mismatch: {states.shape}"
    assert policies.shape[1] == expected_size, f"Policies shape mismatch: {policies.shape}"
    assert values.shape[0] == states.shape[0], f"Values length mismatch: {values.shape}"

    return {
        'states': states,
        'policies': policies,
        'values': values
    }

def plot_status(outcomes, epsilons, n_trials, trial):
    if trial == 0:
        return
    outcomes = np.array(outcomes)
    n_per = 10
    n_bins = (trial + 1) // n_per
    if n_bins == 0:
        return
    outcome_rows = outcomes[:n_per * n_bins].reshape((-1, n_per))
    outcome_rows = outcome_rows[:trial // n_per + 1, :]
    avgs = np.mean(outcome_rows, axis=1)
    
    plt.subplot(3, 1, 1)
    xs = np.linspace(n_per, n_per * n_bins, len(avgs))
    plt.plot(xs, avgs)
    plt.ylim(-1.1, 1.1)
    plt.xlabel('Games')
    plt.ylabel('Mean of Outcomes') # \n(0=draw, 1=X win, -1=O win)')
    plt.title(f'Bins of {n_per:d} Games')
    
    plt.subplot(3, 1, 2)
    plt.plot(xs, np.sum(outcome_rows == -1, axis=1), 'r-', label='Losses')
    plt.plot(xs, np.sum(outcome_rows == 0, axis=1), 'b-', label='Draws')
    plt.plot(xs, np.sum(outcome_rows == 1, axis=1), 'g-', label='Wins')
    plt.legend(loc='center')
    plt.ylabel(f'Number of Games\nin Bins of {n_per:d}')
    
    plt.subplot(3, 1, 3)
    plt.plot(epsilons[:trial])
    plt.ylabel(r'$\epsilon$')

def setup_standardization(Qnet, Xmeans, Xstds, Tmeans, Tstds):
    Qnet.X_means = np.array(Xmeans)
    Qnet.X_stds = np.array(Xstds)
    Qnet.T_means = np.array(Tmeans)
    Qnet.T_stds = np.array(Tstds)

def move_to_location(move, board_size):
    # convert a move index to a location (e.g. move=2 gives [0,2], the third cell from the left in the top row)
    h = move // board_size
    w = move % board_size
    return [h, w]

def location_to_move(location, board_size):
    # convert a location to a move index
    # the location must contain 2 values [h,w]
    assert len(location) == 2, "location must contain 2 values [h,w]"
    h = location[0]
    w = location[1]
    move = h*board_size+w
    # moves outside the board do not exist
    assert move in range(board_size*board_size), "move is outside the board"
    return move

def show_board(states, board_size):
    board = np.zeros((board_size, board_size))
    for i in range(len(states)):
        h, w = move_to_location(i, board_size)
        board[h, w] = states[i]
    print(board)


def load_checkpoint(checkpoint_path):
    """Load weights and config from a checkpoint"""
    checkpoint = np.load(checkpoint_path, allow_pickle=True)
    weights = checkpoint['weights']
    config = checkpoint['config'].item()  # Convert from np.void to dict
    return weights, config
