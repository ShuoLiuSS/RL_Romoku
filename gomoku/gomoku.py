import numpy as np

class Board:
    """Board game logic"""
    def __init__(self, **kwargs):
        self.width = int(kwargs.get('width', 6))   # board width
        self.height = int(kwargs.get("height", 6))  # board height
        self.states = {}  # board state is a dict; key: move index, value: player piece type
        self.n_in_row = int(kwargs.get('n_in_row', 5))  # five in a row wins
        self.players = [1, 2]
        self.current_player = None
        self.available = None
        self.last_move = None

    def init_board(self, start_player=0):
        # initialise the board
        # raise an error if the board width or height is less than 5 (this is five-in-a-row)
        assert (self.width >= self.n_in_row and self.height >= self.n_in_row), \
            'board width and height cannot be less than {}'.format(self.n_in_row)
        self.current_player = self.players[start_player]  # player who moves first
        self.available = list(range(self.width * self.height))  # initialise the set of available positions
        self.states = {}  # initialise the board state (empty dict: no moves yet)
        self.last_move = -1  # initialise the last move position

    def move_to_location(self, move):
        # convert a move index to a location (e.g. move=2 gives [0,2], the third cell from the left in the top row)
        h = move // self.width
        w = move % self.width
        return [h, w]

    def location_to_move(self, location):
        # convert a location to a move index
        # the location must contain 2 values [h,w]
        assert len(location) == 2, "location must contain 2 values [h,w]"
        h = location[0]
        w = location[1]
        move = h*self.width+w
        # moves outside the board do not exist
        assert move in range(self.width*self.height), "move is outside the board"
        return move

    def current_state(self):
        """
        Return the board state from the current player's perspective.
        State shape: 4 * width * height
        # four 15x15 binary feature planes describe the current position
        # planes 1 and 2 mark the current player's and the opponent's stones: 1 where a stone is, 0 elsewhere
        # plane 3 marks the opponent's most recent move: a single 1, all other cells 0
        # plane 4 indicates whether the current player moved first: all 1s if so, otherwise all 0s
        """
        square_state = np.zeros((4, self.width, self.height))
        if self.states:
            moves, players = np.array(list(zip(*self.states.items())))
            move_curr = moves[players == self.current_player]  # all moves on the board that belong to the current player
            move_oppo = moves[players != self.current_player]  # all moves on the board that belong to the opponent
            square_state[0][move_curr // self.width, move_curr % self.width] = 1  # fill feature plane 1 (current player)
            square_state[1][move_oppo // self.width, move_oppo % self.width] = 1  # fill feature plane 2 (opponent)
            # mark the last move position
            square_state[2][self.last_move // self.width, self.last_move % self.width] = 1  # fill feature plane 3 (opponent's most recent move)
        # fill feature plane 4: all 1s if the current player moved first, otherwise all 0s
        if len(self.states) % 2 == 0:
            square_state[3][:, :] = 1.0
        # flip each plane vertically (first row becomes last row, second row becomes second-to-last, ...)
        return square_state[:, ::-1, :]  # ???

    def do_move(self, move):
        # update the board state with the move
        self.states[move] = self.current_player  # record the move in the board state
        self.available.remove(move)  # remove the position from the available positions
        self.current_player = self.players[(self.current_player+2) % 2]  # switch the current player
        self.last_move = move  # record the last move position

    def has_a_winner(self):
        # check whether there is a winner
        # all occupied positions on the board
        moved = set(range(self.width*self.height)) - set(self.available)
        if len(moved) < self.n_in_row + 2:
            return False, -1

        # loop over the occupied positions
        for m in moved:
            h = m // self.width
            w = m % self.width  # coordinates of the stone
            player = self.states[m]  # player who owns this stone

            # check every winning direction
            # five in a row horizontally
            if w in range(self.width-self.n_in_row+1) and \
               len(set(self.states.get(i, -1) for i in range(m, m+self.n_in_row))) == 1:
                return True, player

            # five in a row vertically
            if h in range(self.height-self.n_in_row+1) and \
               len(set(self.states.get(i, -1) for i in range(m, m+self.n_in_row*self.width, self.width))) == 1:
                return True, player

            # five in a row diagonally, top-left to bottom-right
            if w in range(self.width-self.n_in_row+1) and h in range(self.height-self.n_in_row+1) and \
               len(set(self.states.get(i, -1) for i in range(m, m+self.n_in_row*(self.width+1), self.width+1))) == 1:
                return True, player

            if w in range(self.n_in_row-1, self.width) and h in range(self.height-self.n_in_row+1) and \
               len(set(self.states.get(i, -1) for i in range(m, m+self.n_in_row*(self.width-1), self.width-1))) == 1:
                return True, player

        return False, -1

    def game_end(self):
        """Check whether the game has ended"""
        win, winner = self.has_a_winner()
        if win:
            return True, winner
        elif not len(self.available):
            # board is full with no winner
            return True, -1
        return False, -1

    def get_current_player(self):
        return self.current_player
