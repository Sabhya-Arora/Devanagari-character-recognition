from neural_network import NeuralNetwork, load_data, load_digits
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import sys

train_data_path = sys.argv[1]
test_data_path = sys.argv[2]
output_folder_path = sys.argv[3]
output_file_path = output_folder_path + '/prediction_f.csv'

X_train, y_train = load_data(train_data_path)
X_test, y_test = load_data(test_data_path)

X_train_digits, y_train_digits = load_digits(train_data_path)
X_test_digits, y_test_digits = load_digits(test_data_path)

nn_consonant = NeuralNetwork(num_features=X_train.shape[1], mini_batch_size=32, neurons_list=[512,256,128, 64], target_classes=36, activation='relu')
nn_consonant.fit(X_train, y_train, learning_rate=0.01)
nn = NeuralNetwork(num_features=X_train_digits.shape[1], mini_batch_size=32, neurons_list=[512,256,128, 64], target_classes=10, activation='relu')
nn.fit(X_train_digits, y_train_digits, learning_rate=0.01, epochs=20, X_test=X_test_digits, y_test=y_test_digits)
#plot f1 scores across epochs
plt.plot(range(1, len(nn.f1_history_train)+1), nn.f1_history_train, '-o', label='Train F1 Score w/o transfer')
plt.plot(range(1, len(nn.f1_history_test)+1), nn.f1_history_test, '-s', label='Test F1 Score w/o transfer')
all_preds = []

y_pred = nn.predict(X_test)
all_preds.append(y_pred)


nn_digits = NeuralNetwork(num_features=X_train.shape[1], mini_batch_size=32, neurons_list=[512,256,128, 64], target_classes=10, activation='relu')
# Transfer learned parameters except for the output layer whose weights are initialized as done when training from scratch
nn_digits.parameters = nn_consonant.parameters
layer_input_size = 64   # from last hidden layer
layer_output_size = 10  # for digits 0–9

# Xavier initialization (Softmax output)
weight_scale = np.sqrt(1.0 / layer_input_size)

nn_digits.parameters['W5'] = np.random.randn(layer_output_size, layer_input_size) * weight_scale
nn_digits.parameters['b5'] = np.zeros((layer_output_size, 1))
nn_digits.fit(X_train_digits, y_train_digits, learning_rate=0.01, epochs=20, X_test=X_test_digits, y_test=y_test_digits)

y_pred = nn_digits.predict(X_train_digits)
all_preds.append(y_pred)


plt.plot(range(1, len(nn_digits.f1_history_train)+1), nn_digits.f1_history_train, '-o', label='Train F1 Score w transfer')
plt.plot(range(1, len(nn_digits.f1_history_test)+1), nn_digits.f1_history_test, '-s', label='Test F1 Score w transfer')
plt.legend()
plt.xlabel("Epochs")
plt.ylabel("F1 Score")
plt.title("F1 Score vs Epochs for transfer Task")
plt.savefig('f1_vs_epochs_transfer.png')

# Stack vertically: first model’s predictions, then second’s, etc.
final_output = np.concatenate(all_preds, axis=0)
# Write to one-column CSV
pd.DataFrame(final_output).to_csv(output_file_path, index=False, header=False)