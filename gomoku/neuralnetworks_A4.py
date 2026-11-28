import numpy as np
import optimizers as opt
import mlfuncs
import sys  # for sys.float_info.epsilon

######################################################################
## class NeuralNetwork()
######################################################################

class NeuralNetwork():

    def __init__(self, n_inputs, n_hidden_units_by_layers, n_outputs):
        '''
        n_inputs: int
        n_hidden_units_by_layers: list of ints, or empty
        n_outputs: int
        '''

        self.n_inputs = n_inputs
        self.n_hidden_units_by_layers = n_hidden_units_by_layers
        self.n_outputs = n_outputs

        # Build list of shapes for weight matrices in each layera
        shapes = []
        n_in = n_inputs
        for nu in self.n_hidden_units_by_layers + [n_outputs]:
            shapes.append((n_in + 1, nu))
            n_in = nu

        self.all_weights, self.Ws = self._make_weights_and_views(shapes)
        self.all_gradients, self.Grads = self._make_weights_and_views(shapes)

        self.total_epochs = 0
        self.error_trace = []
        self.X_means = None
        self.X_stds = None
        self.T_means = None
        self.T_stds = None

        self.kind = 'regression'

    def _make_weights_and_views(self, shapes):
        '''
        shapes: list of pairs of ints for number of rows and columns
                in each layer
        Returns vector of all weights, and views into this vector
                for each layer
        '''
        all_weights = np.hstack([np.random.uniform(-0.1, 0.1, size=shape).flat
                             for shape in shapes])
        # Build list of views by reshaping corresponding elements
        # from vector of all weights into correct shape for each layer.
        views = []
        first_element = 0
        for shape in shapes:
            n_elements = shape[0] * shape[1]
            last_element = first_element + n_elements
            views.append(all_weights[first_element:last_element]
                         .reshape(shape))
            first_element = last_element

        return all_weights, views

    def __repr__(self):
        return '{type(self).__name__}({self.n_inputs}, ' + \
            '{self.n_hidden_units_by_layers}, {self.n_outputs})'

    def __str__(self):
        s = self.__repr__()
        if self.total_epochs > 0:
            s += '\n Trained for {self.total_epochs} epochs.'
            s += '\n Final objective value is {self.error_trace[-1]:.4g}.'
        return s
 
    def _standardize(self, X, T=None):
        if self.X_means is None:
            self.X_means = X.mean(axis=0)
            self.X_stds = X.std(axis=0)
            self.X_stds[self.X_stds == 0] = 1
            if T is not None:
                self.T_means = T.mean(axis=0)
                self.T_stds = T.std(axis=0)

        # Standardize X and T
        X = (X - self.X_means) / self.X_stds
        if T is not None:
            T = (T - self.T_means) / self.T_stds

        if T is not None:
            return X, T
        else:
            return X
            
    def _unstandardize_T(self, T):
        if self.T_means is not None:
            return T * self.T_stds + self.T_means
        else:
            return T

    # Only used for classification networks
    def _make_indicator_vars(self, T):
        '''Assumes argument is N x 1, N samples each being integer class label.'''
        # Make sure T is two-dimensional. Should be nSamples x 1.
        if T.ndim == 1:
            T = T.reshape((-1, 1))    
        return (T == self.classes).astype(float)  # to work on GPU

    def _error_convert(self, err):
        sqrt_err = np.sqrt(err) * self.T_stds
        return sqrt_err[0] if isinstance(sqrt_err, np.ndarray) else sqrt_err 

    def make_batches(X, T, batch_size=None):
        if batch_size is None:
            yield X, T

    def train(self, X, T, n_epochs, method='sgd', learning_rate=None, momentum=0.1, batch_size=None, verbose=True):
        '''
        X: n_samples x n_inputs matrix of input samples, one per row
        T: n_samples x n_outputs matrix of target output values,
            one sample per row
        n_epochs: number of passes to take through all samples
            updating weights each pass
        method: 'sgd', 'adam', or 'scg'
        learning_rate: factor controlling the step size of each update
        '''

        if self.kind == 'regression':
            X, T = self._standardize(X, T)
        else:
            X = self._standardize(X)
            T = self._make_indicator_vars(T)
        
        # Instantiate Optimizers object by giving it vector of all weights

        self.error_trace = []

        if method == 'sgd':
            optimizer = opt.SGD(self.all_weights)
        elif method == 'adam':
            optimizer = opt.Adam(self.all_weights)
        # elif method == 'scg':
        #     print('SCG needs work!!!!')
        #     optimizer = opt.SCG(self.all_weights)
        else:
            raise Exception("method must be 'sgd', or 'adam')  # , or 'scg'")

        print_every = n_epochs // 10
        if print_every == 0:
            print_every = 1

        for epoch in range(n_epochs):

            batches = mlfuncs.make_batches(X, T, batch_size)
            n_batches = 0
            for Xbatch, Tbatch in batches:

                # print('Training {epoch=} {batchi=}')
                error = optimizer.step(self._error_f, self._gradient_f, fargs=[Xbatch, Tbatch],
                                       learning_rate=learning_rate, momentum=momentum)
                n_batches += 1

            self.error_trace.append(self._error_convert(error))

            if verbose and ((epoch + 1) == n_epochs or (epoch + 1) % print_every == 0):
                print('{method}: Epoch {epoch+1:d} {n_batches=:d} ObjectiveF={self.error_trace[-1]:.5f}')

        self.total_epochs += len(self.error_trace)

        # Return neural network object to allow applying other methods
        # after training, such as:    Y = nnet.train(X, T, 100, 0.01).use(X)

        return self

    def _forward(self, X):
        '''X assumed to be standardized'''
        self.Ys = [X]  # Shape: (batch_size, n_inputs)
        
        # Hidden layers
        current_layer = X
        for i, W in enumerate(self.Ws[:-1]):
            # Matrix multiply with weights (excluding bias)
            weights = W[1:, :]  # Shape should be (n_inputs, n_hidden)
            bias = W[0:1, :]    # Shape should be (1, n_hidden)
            
            # Forward computation
            current_layer = current_layer @ weights + bias  # Linear transformation
            current_layer = np.tanh(current_layer)         # Activation
            self.Ys.append(current_layer)
        
        # Output layer (no activation)
        final_W = self.Ws[-1]
        output = current_layer @ final_W[1:, :] + final_W[0:1, :]
        self.Ys.append(output)
        
        return self.Ys

    # Function to be minimized by optimizer method, mean squared error
    def _error_f(self, X, T):
        Ys = self._forward(X)
        mean_sq_error = np.mean((T - Ys[-1]) ** 2)
        return mean_sq_error

    # Gradient of function to be minimized for use by optimizer method
    def _gradient_f(self, X, T):
        # Assumes forward_pass just called with layer outputs saved in self.Ys.
        n_samples = X.shape[0]
        n_outputs = T.shape[1]

        # D is delta matrix to be back propagated
        D = -(T - self.Ys[-1]) / (n_samples * n_outputs)
        self._backpropagate(D)

        return self.all_gradients

    def _backpropagate(self, D):
        """
        Backpropagate error gradients through the network
        D: delta matrix of shape (batch_size, n_outputs)
        """
        n_layers = len(self.n_hidden_units_by_layers) + 1
        
        for layeri in range(n_layers - 1, -1, -1):
            # Ensure shapes are correct for batch processing
            # gradient of all but bias weights
            self.Grads[layeri][1:, :] = self.Ys[layeri].T @ D
            
            # gradient of just the bias weights - sum across batch
            self.Grads[layeri][0:1, :] = np.sum(D, axis=0, keepdims=True)
            
            # Back-propagate this layer's delta to previous layer
            if layeri > 0:
                D = (D @ self.Ws[layeri][1:, :].T) * (1 - self.Ys[layeri] ** 2)

    def use(self, X):
        '''X assumed to not be standardized'''
        # Standardize X
        X = self._standardize(X)
        Ys = self._forward(X)
        # Unstandardize output Y before returning it
        return self._unstandardize_T(Ys[-1])

    def get_error_trace(self):
        return self.error_trace


class PolicyNetwork(NeuralNetwork):
    """Policy network for MCTS that predicts move probabilities"""
    
    def __init__(self, board_size, n_hidden_units_by_layers=[256, 128]):
        self.board_size = board_size
        n_inputs = board_size * board_size  
        n_outputs = board_size * board_size  
        super().__init__(n_inputs, n_hidden_units_by_layers, n_outputs)
        
        # Initialize weights with smaller values
        for W in self.Ws:
            W *= 0.1

    def _forward(self, X):
        '''Override forward pass to include softmax at output'''
        # Ensure input has correct shape
        if X.ndim == 1:
            X = X.reshape(1, -1)
            
        self.Ys = super()._forward(X)
        
        # Verify and reshape output if needed
        expected_size = self.board_size * self.board_size
        if self.Ys[-1].shape[1] != expected_size:
            # Try to reshape if dimensions match
            total_elements = self.Ys[-1].shape[0] * self.Ys[-1].shape[1]
            if total_elements == expected_size:
                self.Ys[-1] = self.Ys[-1].reshape(1, expected_size)
            else:
                raise ValueError(f"Invalid shape before softmax: {self.Ys[-1].shape}, expected (batch_size,{expected_size})")
        
        # Apply softmax to output layer
        self.Ys[-1] = self._softmax(self.Ys[-1])
        return self.Ys

    def _softmax(self, x):
        """Compute softmax values for each set of scores in x."""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def _error_f(self, X, T):
        """Cross-entropy loss for policy network"""
        Ys = self._forward(X)
        # Add small epsilon to avoid log(0)
        return -np.mean(np.sum(T * np.log(Ys[-1] + 1e-10), axis=1))

    def predict(self, state):
        """Get move probabilities for a given board state"""
        if state.ndim == 1:
            state = state.reshape(1, -1)
            
        # Get predictions
        probs = self.use(state)
        
        # Ensure proper shape
        if probs.ndim == 1:
            probs = probs.reshape(1, self.board_size * self.board_size)
        
        # Verify dimensions
        if probs.shape[1] != self.board_size * self.board_size:
            # Try to reshape if possible
            total_elements = probs.shape[0] * probs.shape[1]
            if total_elements == self.board_size * self.board_size:
                probs = probs.reshape(1, self.board_size * self.board_size)
            else:
                raise ValueError(f"Policy network output shape {probs.shape} doesn't match expected shape (batch_size,{self.board_size * self.board_size})")
        
        # Ensure non-negative probabilities
        probs = np.maximum(probs, 1e-8)
        
        # Normalize probabilities
        probs = probs / np.sum(probs, axis=1, keepdims=True)
        
        return probs

class ValueNetwork(NeuralNetwork):
    def __init__(self, board_size, n_hidden_units_by_layers=[256, 128]):
        n_inputs = board_size * board_size
        n_outputs = 1
        super().__init__(n_inputs, n_hidden_units_by_layers, n_outputs)
        self.board_size = board_size
        
        # Initialize weights with smaller values
        for W in self.Ws:
            W *= 0.1
            
        # Add dropout rate for training
        self.dropout_rate = 0.3
        self.is_training = True

    def _forward(self, X):
        '''Override forward pass to include dropout and proper scaling'''
        self.Ys = [X]
        current_layer = X
        
        # Hidden layers with dropout during training
        for i, W in enumerate(self.Ws[:-1]):
            weights = W[1:, :]
            bias = W[0:1, :]
            
            # Forward computation
            current_layer = current_layer @ weights + bias
            current_layer = np.tanh(current_layer)
            
            # Apply dropout during training
            if self.is_training:
                mask = (np.random.rand(*current_layer.shape) > self.dropout_rate)
                current_layer *= mask / (1 - self.dropout_rate)  # Scale to maintain expected value
                
            self.Ys.append(current_layer)
        
        # Output layer with scaled tanh
        final_W = self.Ws[-1]
        output = current_layer @ final_W[1:, :] + final_W[0:1, :]
        
        # Scale output to be between -0.7 and 0.7 to avoid saturation
        output = 0.7 * np.tanh(0.5 * output)
        self.Ys.append(output)
        
        return self.Ys

    def predict(self, state):
        """Get position evaluation for a given board state"""
        # Turn off dropout for prediction
        if state.ndim == 1:
            state = state.reshape(1, -1)
            
        value = self.use(state)  # Use the base class's use() method
        
        # Ensure we return a scalar value
        result = float(value.item()) if isinstance(value, np.ndarray) else float(value)
        result = np.clip(result, -0.99, 0.99)  # Clip to avoid extreme values
        
        return result

    def train(self, X, T, n_epochs, **kwargs):
        """Ensure training mode is on"""
        self.is_training = True
        result = super().train(X, T, n_epochs, **kwargs)
        self.is_training = False
        return result

def create_dual_network(board_size):
    """Creates policy and value networks specifically for MCTS player"""
    class ValueNetwork(NeuralNetwork):
        def __init__(self, board_size, n_hidden_units_by_layers=[256, 128]):
            n_inputs = board_size * board_size
            n_outputs = 1
            super().__init__(n_inputs, n_hidden_units_by_layers, n_outputs)
            self.board_size = board_size

        def predict(self, state):
            if state.ndim == 1:
                state = state.reshape(1, -1)
            value = self.use(state)
            result = float(value.item()) if isinstance(value, np.ndarray) else float(value)
            return np.clip(result, -0.99, 0.99)

    class PolicyNetwork(NeuralNetwork):
        def __init__(self, board_size, n_hidden_units_by_layers=[256, 128]):
            n_inputs = board_size * board_size  
            n_outputs = board_size * board_size  
            super().__init__(n_inputs, n_hidden_units_by_layers, n_outputs)
            self.board_size = board_size

        def predict(self, state):
            if state.ndim == 1:
                state = state.reshape(1, -1)
            probs = self.use(state)
            if probs.ndim == 1:
                probs = probs.reshape(1, self.board_size * self.board_size)
            probs = np.maximum(probs, 1e-8)
            probs = probs / np.sum(probs, axis=1, keepdims=True)
            return probs

    # Create networks with consistent architecture
    hidden_layers = [board_size * board_size, board_size * board_size]
    
    policy_net = PolicyNetwork(board_size, hidden_layers)
    value_net = ValueNetwork(board_size, hidden_layers)
    
    return policy_net, value_net


