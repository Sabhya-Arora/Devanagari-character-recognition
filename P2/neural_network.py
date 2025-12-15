import numpy as np
import os
from PIL import Image
from sklearn.metrics import f1_score

class NeuralNetwork:
    def __init__(self, mini_batch_size, num_features, neurons_list, target_classes, activation = 'sigmoid'):
        self.mini_batch_size = mini_batch_size
        self.num_features = num_features
        self.neurons_list = neurons_list
        self.target_classes = target_classes
        self.activation = activation
        self.parameters = self.initialize_parameters()
    
    def initialize_parameters(self):
        '''
        Initialize the weights and biases of the neural network
        
        Returns:
            parameters: dict
                A dictionary containing the weights and biases of each layer
        '''
        parameters = {}
        layer_input_size = self.num_features

        for layer_idx, layer_output_size in enumerate(self.neurons_list):
            if self.activation == 'relu':
                # He initialization
                weight_scale = np.sqrt(2.0 / layer_input_size)
            else:
                # Xavier initialization for sigmoid/tanh
                weight_scale = np.sqrt(1.0 / layer_input_size)

            parameters[f'W{layer_idx+1}'] = np.random.randn(layer_output_size, layer_input_size) * weight_scale
            parameters[f'b{layer_idx+1}'] = np.zeros((layer_output_size, 1))
            layer_input_size = layer_output_size

        # Output layer — use Xavier (softmax is similar to linear)
        weight_scale = np.sqrt(1.0 / layer_input_size)
        parameters[f'W{len(self.neurons_list)+1}'] = np.random.randn(self.target_classes, layer_input_size) * weight_scale
        parameters[f'b{len(self.neurons_list)+1}'] = np.zeros((self.target_classes, 1))

        return parameters

    def fit(self, X, y, learning_rate=0.01, epochs=300, epsilon=1e-4, X_test=None, y_test=None):
        '''
        Train the neural network using the given training data
        
        Args:
            X: np.array of shape (N, D)
                where N is the number of samples and D is the flattened dimension of each image
                
            y: np.array of shape (N,)
                where N is the number of samples and y[i] is the class of the ith sample
                
            learning_rate: float
                The learning rate for gradient descent
                
            epochs: int
                The number of epochs to train the model
        '''
        num_samples = X.shape[0]
        old_loss = float('inf')
        self.f1_history_train = []
        self.f1_history_test = []
        for epoch in range(epochs):
            # Shuffle the data at the beginning of each epoch
            perm = np.random.permutation(num_samples)
            loss = 0
            X_shuffled = X[perm]
            y_shuffled = y[perm]
            probs = None
            for batch_start in range(0, num_samples, self.mini_batch_size):
                batch_end = min(batch_start + self.mini_batch_size, num_samples)
                X_batch = X_shuffled[batch_start:batch_end]
                y_batch = y_shuffled[batch_start:batch_end]
                probs, store = self.forward_propagation(X_batch)
                self.backpropagation(X_batch, y_batch, store)
                self.update_parameters(learning_rate)
                loss += self.calculate_loss(probs, y_batch)
            avg_loss = loss / (num_samples / self.mini_batch_size)
            if abs(old_loss - avg_loss) < epsilon:
                print('Converged at epoch:', epoch+1)
                break
            old_loss = avg_loss
            f1_train = f1_score(y, np.argmax(self.forward_propagation(X)[0], axis=1), average='macro')
            f1_test = f1_score(y_test, np.argmax(self.forward_propagation(X_test)[0], axis=1), average='macro') if X_test is not None and y_test is not None else 0
            if epoch % 20 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss}")
            self.f1_history_train.append(f1_train)
            if X_test is not None and y_test is not None:
                self.f1_history_test.append(f1_test)


    def activation_function(self, Z):
        '''
        Apply the activation function (sigmoid) to the input
        
        Args:
            Z: np.array
                The input to the activation function
                
        Returns:
            A: np.array
                The output after applying the activation function
        '''
        if self.activation == 'sigmoid':
            return 1/(1 + np.exp(-Z))  # Sigmoid activation
        elif self.activation == 'relu':
            return np.maximum(0, Z)     # ReLU activation


    def softmax(self, Z):
        '''
        Apply the softmax function to the input
        
        Args:
            Z: np.array of shape (B, C)
                where C is the number of classes and B is the mini-batch size
                
        Returns:
            A: np.array of shape (B, C)
                The output after applying the softmax function
        '''
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))  # for numerical stability
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def forward_propagation(self, X_batch):
        '''
        Perform forward propagation on a mini-batch of data
        
        Args:
            X_batch: np.array of shape (B, D)
                where B is the mini-batch size and D is the flattened dimension of each image
                
        Returns:
            output: np.array of shape (B, C)
                where C is the number of target classes and output[i][j] is the predicted probability
                of the ith sample in the mini-batch belonging to class j
        '''
        in_next = X_batch.T  # Shape: (D, B)
        store = {}
        for layer_idx in range(1, len(self.neurons_list) + 2):
            W = self.parameters[f'W{layer_idx}']  # Shape: (neurons_in_current_layer, neurons_in_previous_layer)
            b = self.parameters[f'b{layer_idx}']  # Shape: (neurons_in_current_layer, 1)
            Z = W @ in_next + b  # Shape: (neurons_in_current_layer, B)
            if layer_idx != len(self.neurons_list) + 1:
                A = self.activation_function(Z)  # Shape: (neurons_in_current_layer, B)
                store[f'A{layer_idx}'] = A # output of current layer
                in_next = A
            else:
                in_next = Z  # For the output layer, we will apply softmax later
            store[f'Z{layer_idx}'] = Z # linear output of current layer
        final_probs = self.softmax(in_next.T)
        store[f'A{len(self.neurons_list) + 1}'] = final_probs
        return final_probs, store

        
    def backpropagation(self, X_batch, y_batch, store):
        '''
        Perform backpropagation on a mini-batch of data to update the model parameters using cross entropy loss

        Args:
            X_batch: np.array of shape (B, D)
                where B is the mini-batch size and D is the flattened dimension of each image

            y_batch: np.array of shape (B,)
                where B is the mini-batch size and y_batch[i] is the class index of the ith sample
        '''
        m = X_batch.shape[0]  # mini-batch size (B)
        self.gradients = {}   # Store gradients dW, db

        # --- 1. One-hot encode y_batch ---
        # Y will have shape (B, C)
        Y_one_hot = np.zeros((m, self.target_classes))
        Y_one_hot[np.arange(m), y_batch] = 1

        # --- 2. Initial Gradient (Output Layer) ---
        # Derivative of Cross-Entropy + Softmax wrt Z_L
        # AL has shape (B, C), Y_one_hot has shape (B, C)
        # We need dZ_L with shape (C, B) for consistency in the loop
        AL = store[f'A{len(self.neurons_list) + 1}'] # Final probabilities, shape (B, C)
        dZ_L = (AL - Y_one_hot).T  # Transpose to get shape (C, B)

        # --- 3. Loop Backwards ---
        L = len(self.neurons_list) + 1 # Total number of layers
        store['A0'] = X_batch.T  # Input data, shape (D, B)
        for layer_idx in range(L, 0, -1):
            # Retrieve cached values for the current layer (L)
            Z_curr = store[f'Z{layer_idx}'] # Shape (neurons_curr, B)
            # Activation from the PREVIOUS layer (L-1)
            # A0 is the input X_batch.T
            A_prev = store[f'A{layer_idx-1}'] # Shape (neurons_prev, B)

            # Retrieve weight matrix for the current layer
            W_curr = self.parameters[f'W{layer_idx}'] # Shape (neurons_curr, neurons_prev)

            # --- 4. Calculate Gradients for W and b (Current Layer) ---
            # dZ_curr has shape (neurons_curr, B)
            # A_prev has shape (neurons_prev, B) -> A_prev.T has shape (B, neurons_prev)
            # dW = dZ @ A_prev.T -> shape (neurons_curr, neurons_prev)
            dW = (1/m) * dZ_L @ A_prev.T
            db = (1/m) * np.sum(dZ_L, axis=1, keepdims=True) # Shape (neurons_curr, 1)

            # Store gradients
            self.gradients[f'dW{layer_idx}'] = dW
            self.gradients[f'db{layer_idx}'] = db

            # --- 5. Calculate Gradient for Previous Activation (dA_prev) ---
            # Only needed if this is NOT the first layer (layer_idx > 1)
            if layer_idx > 1:
                # W_curr has shape (neurons_curr, neurons_prev)
                # W_curr.T has shape (neurons_prev, neurons_curr)
                # dZ_curr has shape (neurons_curr, B)
                # dA_prev = W.T @ dZ -> shape (neurons_prev, neurons_curr) @ (neurons_curr, B) = (neurons_prev, B)
                dA_prev = W_curr.T @ dZ_L

                # --- 6. Calculate Gradient for Previous Pre-activation (dZ_prev) ---
                # Retrieve Z and A for the PREVIOUS layer (L-1)
                Z_prev = store[f'Z{layer_idx-1}']
                # We need the activation output A of the previous layer *before* it was passed to the next
                # The input to the derivative function should be the activation output A, not Z
                A_curr_prev_layer = store[f'A{layer_idx-1}'] # Activation output of layer L-1

                # dZ_prev = dA_prev * activation_derivative(Z_prev) -> element-wise product
                # Shape (neurons_prev, B) * (neurons_prev, B) = (neurons_prev, B)
                if self.activation == 'sigmoid':
                    dZ_prev = dA_prev * A_curr_prev_layer * (1 - A_curr_prev_layer) # Pass A to derivative
                elif self.activation == 'relu':
                    dZ = np.array(Z_prev, copy=True)
                    # Derivative is 1 where Z > 0
                    dZ[Z_prev > 0] = 1

                    # Derivative is 0 where Z <= 0 (this handles the z=0 case by setting it to 0)
                    dZ[Z_prev <= 0] = 0
                    dZ_prev = dA_prev * dZ  # ReLU derivative

                # --- 7. Update dZ for the next iteration (moving backwards) ---
                dZ_L = dZ_prev # This becomes the dZ for the layer L-1 in the next loop cycle

        # The gradients dictionary is now populated
        return self.gradients
    
    def update_parameters(self, learning_rate):
        ''' Updates parameters using gradients computed during backprop '''
        L = len(self.neurons_list) + 1
        for l in range(1, L + 1):
            self.parameters[f"W{l}"] -= learning_rate * self.gradients[f"dW{l}"]
            self.parameters[f"b{l}"] -= learning_rate * self.gradients[f"db{l}"]
    
    def predict(self, X):
        '''
        Predict the class labels for the input data
        
        Args:
            X: np.array of shape (N, D)
                where N is the number of samples and D is the flattened dimension of each image
                
        Returns:
            y_pred: np.array of shape (N,)
                where N is the number of samples and y_pred[i] is the predicted class of the ith sample
        '''
        probs, _ = self.forward_propagation(X)  # Shape: (N, C)
        y_pred = np.argmax(probs, axis=1)
        return y_pred
    
    def evaluate(self, X, y):
        '''
        Evaluate the model on the given data
        
        Args:
            X: np.array of shape (N, D)
                where N is the number of samples and D is the flattened dimension of each image
                
            y: np.array of shape (N,)
                where N is the number of samples and y[i] is the true class of the ith sample
                
        Returns:
            accuracy: float
                The accuracy of the model on the given data
        '''
        y_pred = self.predict(X)
        accuracy = np.sum(y_pred == y) / len(y)
        return accuracy
    
    def calculate_loss(self, y_pred_probs, y_true):
        ''' Calculates the cross-entropy loss. '''
        m = y_true.shape[0] # Number of samples (B)
        # Create one-hot encoding for y_true
        y_true_one_hot = np.zeros_like(y_pred_probs)
        y_true_one_hot[np.arange(m), y_true] = 1

        # Calculate cross-entropy loss
        # Add a small epsilon for numerical stability (avoid log(0))
        epsilon = 1e-9
        loss = - (1/m) * np.sum(y_true_one_hot * np.log(y_pred_probs + epsilon))
        return loss
    

import os
import numpy as np
from PIL import Image

def load_data(data_dir, img_size=(32, 32)):
    X, y = [], []

    classes = sorted(os.listdir(data_dir), key=int) # Sort numerically

    # print(f"Loading data from: {data_dir}")
    # print(f"Found classes (folders): {classes}")

    for cls_name in classes: # cls_name is '1', '2', ..., '36'
        cls_dir = os.path.join(data_dir, cls_name)
        class_index = int(cls_name) - 1 # Convert '1'->0, '2'->1, ..., '36'->35
        if not (0 <= class_index < 36):
            print(f"Warning: Folder name '{cls_name}' is outside expected range 1-36. Skipping.")
            continue
        # ------------------------------------

        print(f" Processing class folder: {cls_name} (Index: {class_index})")
        num_images = 0
        for file in os.listdir(cls_dir):
            img_path = os.path.join(cls_dir, file)
            try:
                # Open image and convert to grayscale ('L' mode)
                img = Image.open(img_path).convert('L')

                # Resize image
                img = img.resize(img_size)

                # Convert to numpy array (dtype float32), NO normalization
                arr = np.array(img, dtype=np.float32) / 255.0

                # Flatten the 32x32 image to a 1024 vector
                X.append(arr.flatten())

                # Append the calculated class index
                y.append(class_index)
                num_images += 1

            except Exception as e:
                print(f" Error processing file {img_path}: {e}")

        print(f"  Loaded {num_images} images for class folder {cls_name}.")

    if not X: # Check if any images were loaded
        print("Warning: No images loaded. Check directory structure and image files.")
        return np.array([]), np.array([])

    return np.array(X), np.array(y)


def load_digits(data_dir, img_size=(32, 32)):
    X, y = [], []

    classes = sorted(os.listdir(data_dir), key=int) # Sort numerically

    print(f"Loading data from: {data_dir}")
    print(f"Found classes (folders): {classes}")

    for cls_name in classes: # cls_name is '37', '38', ..., '46'
        cls_dir = os.path.join(data_dir, cls_name)
        if (cls_name < '37') or (cls_name > '46'):
            continue
        class_index = int(cls_name) - 37 # Convert '37'->0, '38'->1, ..., '46'->9

        print(f" Processing class folder: {cls_name} (Index: {class_index})")
        num_images = 0
        for file in os.listdir(cls_dir):
            img_path = os.path.join(cls_dir, file)
            try:
                # Open image and convert to grayscale ('L' mode)
                img = Image.open(img_path).convert('L')

                # Resize image
                img = img.resize(img_size)

                # Convert to numpy array (dtype float32), NO normalization
                arr = np.array(img, dtype=np.float32) / 255.0

                # Flatten the 32x32 image to a 1024 vector
                X.append(arr.flatten())

                # Append the calculated class index
                y.append(class_index)
                num_images += 1

            except Exception as e:
                print(f" Error processing file {img_path}: {e}")

        print(f"  Loaded {num_images} images for class folder {cls_name}.")

    if not X: # Check if any images were loaded
        print("Warning: No images loaded. Check directory structure and image files.")
        return np.array([]), np.array([])

    return np.array(X), np.array(y)
