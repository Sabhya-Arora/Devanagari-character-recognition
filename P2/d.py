from neural_network import NeuralNetwork, load_data
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

import sys

train_data_path = sys.argv[1]
test_data_path = sys.argv[2]
output_folder_path = sys.argv[3]

X_train, y_train = load_data(train_data_path)
X_test, y_test = load_data(test_data_path)
nns = []
precs = []
recalls = []
f1s = []
f1s_test = []
hidden_layer = [[512],[512,256],[512,256,128],[512,256,128,64]]
for layers in hidden_layer:
    print(f"Training Neural Network with hidden layers: {layers} and ReLU activation")
    nn = NeuralNetwork(num_features=X_train.shape[1], mini_batch_size=32, neurons_list=layers, target_classes=36, activation='relu')
    nn.fit(X_train, y_train, learning_rate=0.01)
    nns.append(nn)
    y_pred = nn.predict(X_train)
    y_pred_test = nn.predict(X_test)
    print(classification_report(y_train, y_pred, zero_division=0))
    print(classification_report(y_test, y_pred_test, zero_division=0))

    f1s.append(f1_score(y_train, y_pred, average='macro', zero_division=0))
    f1s_test.append(f1_score(y_test, y_pred_test, average='macro', zero_division=0))

plt.plot([1, 2, 3, 4], f1s)
plt.plot([1, 2, 3, 4], f1s_test)
plt.xlabel("Number of Hidden Layers")
plt.ylabel("F1 Score")
plt.title("Avg F1 Score vs. Depth of Network with ReLU Activation")
plt.legend(["Train", "Test"])
plt.savefig('f1_vs_depth_relu.png')

output_file_path = output_folder_path + '/prediction_d.csv'

all_preds = []

for nn in nns:
    y_pred = nn.predict(X_test)
    all_preds.append(y_pred)

# Stack vertically: first model’s predictions, then second’s, etc.
final_output = np.concatenate(all_preds, axis=0)

# Write to one-column CSV
pd.DataFrame(final_output).to_csv(output_file_path, index=False, header=False)