# %% [markdown]
# # QNN for Binary Classification of MNIST Data
# ### 3.3 QNN_MNIST
# ### James Saslow
# ### 4/29/2024
# 
# _____________________________________________________________________________________________________________________________
# 
# 
# This Jupyter Notebook accomplishes the following tasks
# 
# - Imports *MNIST_dataset.csv* and partitions dataset into training and testing data
# - Trains parameters on Quantum Neural Network model to perform binary classification
# - Trains parameters on Perceptron Neural Network to perform binary classification
#     

# %%
# Importing Packages
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
from sklearn.metrics import accuracy_score
from tensorflow.keras.utils import plot_model


from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import UnitaryGate
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile, qpy

# Custom Packages
import Qfuncs5 as qf                                    # My own custom Qiskit Package
from QuantumNeuralNetwork import QuantumNeuralNetwork   # Custom Made QNN Trainer for our PQC
from NeuralNetScore import nn_confusion                 # Generate confusion matrix for neural net binary classifier


# Setting a Random Seed for Reproducability of Results
np.random.seed(51)

# %% [markdown]
# # Importing 'MNIST_dataset.csv'
# 
# Here, we use pandas to import the 'MNIST_dataset.csv' file.
# 
# We then gather the 'PCA_0', and 'PCA_1' as our two feature variables $x_{0}$, $x_{1}$, and extract their associated class labels by calling the 'binary targets' column.
# 
# Next, we split the dataset such that the first 10,000 of the data is training data and the remaining 4,780 samples are testing data.

# %%
# Importing 'iris_dataset.csv'
df = pd.read_csv('MNIST_dataset.csv')


df

# %%
# Partitioning Dataset into Training and Testing Data

X = df[["PCA_0", "PCA_1"]].values
targets = df["targets"].values

# Partitioning Training Data
x_train = X[:10_000]
binary_targets_train = targets[:10_000]

# Partitioning Testing Data
x_test = X[10_000:]
binary_targets_test = targets[10_000:]

# %%
# Preparing Training Instances for Incremental Learning


# Mini Batch - B0
x_train_mini = x_train[:200]
binary_targets_train_mini = binary_targets_train[:200]

# Mini Batch -B1
x_train_small = x_train[:600]
binary_targets_train_small = binary_targets_train[:600]

# Mini Batch - B2
x_train_medium = x_train[:1500]
binary_targets_train_medium = binary_targets_train[:1500]


# %% [markdown]
# # Loading in Parameterized Quantum Circuit and Training the Quantum Neural Network
# 
# Here, we load in our parameterized quantum circuit file 'parameterized_qc.qpy' and read it as a Qiskit *QuantumCircuit* class and draw the circuit to confirm that the PQC loaded in without any errors.
# 
# Next, we define QNN as a QuantumNeuralNetwork class, specify the number of epochs and learning rate, then use QuantumNeuralNetwork.train() to train the model parameters and assess model performance.
# 
# After, we can use QuantumNeuralNetwork.get() to retrieve the updated model parameters, QuantumNeuralNetwork.confusion_matrix() to assess model error, and QuantumNeuralNetwork.learning_graph() to plot the objective function as a function of epoch.

# %%
# Loading in the PQC
with open("parameterized_qc.qpy", "rb") as qpy_file_read:
    qc = qpy.load(qpy_file_read)[0]

qc.draw("mpl")

# %%
# Building Quantum Neural Network
# Training on the zeroth mini-batch B0

QNN = QuantumNeuralNetwork(qc,x_train_mini, binary_targets_train_mini, x_test, binary_targets_test, \
epoch = 30, lr = 1)


QNN.train()

# %%
# Training on the first mini-batch B1 using Previously Trained Model

QNN = QuantumNeuralNetwork(qc,x_train_small, binary_targets_train_small, x_test, binary_targets_test, \
epoch = 30, lr = 1, w_vec = QNN.get())


QNN.train()

# %%
# Training on the second mini-batch B2 Using the Previously Trained Model

QNN = QuantumNeuralNetwork(qc, x_train_medium, binary_targets_train_medium, x_test, binary_targets_test, \
epoch = 30, lr = 1, w_vec = QNN.get())


QNN.train()

# %%
# Training on the entire training set Using the Previously Trained Model

QNN = QuantumNeuralNetwork(qc, x_train, binary_targets_train, x_test, binary_targets_test, \
epoch = 10, lr = 180, w_vec = QNN.get())

QNN.train()

# %%
# Plotting Confusion Matrix Data
QNN.confusion_matrix(xlabel = 'PCA_0', ylabel = 'PCA_1', vertical = False)

# %% [markdown]
# # Training Perceptron Neural Network using Tensorflow
# 
# 
# Here, we implement a binary classifier via classical machine learning methods. In particular, we employ a perceptron neural network using the Tensorflow package. First, we build our classifier using two input neurons, one output neuron, and a sigmoid activation function. We use 'binary_crossentropy' for our loss function, since it is typically appropriate to use in classification tasks. And, we use stochastic gradient descent as our optimizer. 

# %%
# Building Perceptron Neural Network
model = Sequential()
model.add(Dense(units = 2 , activation= 'sigmoid'))
model.add(Dense(units = 1 , activation= 'sigmoid'))

# Specifying loss function and Training Method
model.compile(loss='binary_crossentropy', optimizer='SGD', metrics=['accuracy'])

# Training CNN
model.fit(x_train, binary_targets_train, epochs=10, batch_size= 1)

# %%
# Assessing model predictions on test data
model_prediction = model.predict(x_test)


# Printing Model Prediction Output
print(model_prediction)

# %%
# Plotting Confusion Matrix Data
nn_confusion(model_prediction, binary_targets_test, x_test)

# %%



