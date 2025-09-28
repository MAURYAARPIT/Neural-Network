# %% [markdown]
# # Quantum Neural Network for Binary Classification of Breast Cancer Data
# ### 3.2 QNN_breast_cancer.ipynb
# ### James Saslow
# ### 4/27/2024
# 
# 
# _______________________________________________________________________________________________________________
# 
# 
# 
# This Jupyter Notebook accomplishes the following tasks:
# - Imports 'breast_cancer_dataset.csv', and splits & formats data into training & testing data
# - Trains parameters on Quantum Neural Network model to perform binary classification
# - Trains parameters on Convolutional Neural Network model to perform binary classification
# 
# The specifics of each task are outlined in more detail each corresponding subsection below.

# %%
#Importing Packages
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import UnitaryGate
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile, qpy

# Custom Packages
import Qfuncs5 as qf                                    # My own custom Qiskit Package
from QuantumNeuralNetwork import QuantumNeuralNetwork   # Custom Made QNN Trainer for our PQC
from NeuralNetScore import nn_confusion                 # Generate confusion matrix for neural net binary classifier

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
from sklearn.metrics import accuracy_score
from tensorflow.keras.utils import plot_model


# Setting a Random Seed For Reproducability
np.random.seed(224)

# %% [markdown]
# # Importing 'breast_cancer_dataset.csv'
# 
# Here, we use pandas to import the 'breast_cancer_dataset.csv' file.
# 
# We then gather the 'Clump_thickness scaled', and 'Uniformity_of_cell_size scaled' as our two feature variables $x_{0}$, $x_{1}$, and extract their associated class labels by calling the 'binary targets' column.
# 
# Next, we split the dataset such that the first 17% of the data is training data and the last 83% is testing data.

# %%
# Importing 'breast_cancer_dataset.csv'
df = pd.read_csv('breast_cancer_dataset.csv')

# Displaying Pandas DataFrame
df

# %%
# Gathering Data from Dataframe
X = df[["Clump_thickness scaled" , "Uniformity_of_cell_size scaled"]].values
binary_targets = df["binary targets"].values

# Partitioning Training Data
x_train = X[:120] # :120
binary_targets_train = binary_targets[:120]

# Partitioning Testing Data
x_test = X[120:]
binary_targets_test = binary_targets[120:]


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
QNN = QuantumNeuralNetwork(qc,x_train, binary_targets_train, x_test, binary_targets_test, \
epoch = 30)

# Training QNN
QNN.train()

# %%
# Getting Trained Model Parameterss
QNN.get()

# %%
# Plotting Confusion Matrix Data
QNN.confusion_matrix(xlabel = "Clump_thickness scaled", ylabel = "Uniformity_of_cell_size scaled", vertical = False)


# %%
# Plotting the cost function as a function of epoch
QNN.learning_graph()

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
model.fit(x_train, binary_targets_train, epochs=100, batch_size= 1)

# %%
# Assessing model predictions on test data
model_prediction = model.predict(x_test)


# Printing Model Prediction Output
print(model_prediction)

# %%
# Plotting Confusion Matrix Data
nn_confusion(model_prediction, binary_targets_test, x_test)

# %%



