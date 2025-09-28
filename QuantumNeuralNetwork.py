"""
Public API:
 - Class: QuantumNeuralNetwork
    - QuantumNeuralNetwork.train()
          Trains QNN and prints training performance on training data per epoch
    - QuantumNeuralNetwork.get()
          Returns model parameters at any training instance
    - QuantumNeuralNetwork.confusion_matrix()
          Returns confusion matrix stats + plots on test data
    - QuantumNeuralNetwork.learning_graph()
          Plots the objective function vs. epoch
"""

# ===================================================================================================
# Importing Packages
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import UnitaryGate
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile, qpy

import Qfuncs5 as qf  # My own custom Qiskit Package
# ===================================================================================================


def _safe_div(numer, denom):
    """Return numer/denom with protection against division-by-zero."""
    return numer / denom if denom != 0 else 0.0


# Defining a Quantum Neural Network Class for training on our PQC
class QuantumNeuralNetwork:
    """
    Class Description:
    An object used to train a 2-input PQC with 4 trainable parameters. Developed to
    handle `parameterized_qc.qpy` produced by `1. generate_pqc.py`.

    Public methods:
      - train(): run gradient descent and print training status per epoch
      - get():   return current parameter vector
      - confusion_matrix(): plots confusion matrix + test scatter and prints metrics
      - learning_graph():   plot cost function vs. epoch
    """

    def __init__(self, qc, x_train, binary_targets_train, x_test, binary_targets_test, **kwargs):
        """
        Initialize variables.

        Params:
            qc  : QuantumCircuit — a PQC with 2 inputs and 4 trainable parameters
            x_train : (N_train x 2) array of training data
            binary_targets_train : array of 0/1 labels for training data
            x_test  : (N_test x 2) array of test data
            binary_targets_test  : array of 0/1 labels for test data

        **kwargs:
            epoch (int) : number of epochs (default=30)
            lr    (float): learning rate (default=1)
            w_vec (np.ndarray): initial parameter vector length 4 (default=random [0,2π))
            shots (int): shots for PQC measurement (default=500_000)
        """
        self.qc = qc

        x0_train, x1_train = np.transpose(x_train)
        self.x0_train = x0_train
        self.x1_train = x1_train
        self.binary_targets_train = binary_targets_train

        x0_test, x1_test = np.transpose(x_test)
        self.x0_test = x0_test
        self.x1_test = x1_test
        self.binary_targets_test = binary_targets_test

        # ==============================================
        # kwargs
        self.epoch = kwargs.get("epoch", 30)
        self.lr = kwargs.get("lr", 1)
        self.w_vec = kwargs.get("w_vec", 2 * np.pi * np.random.random(4))
        self.shots = kwargs.get("shots", 500_000)
        # ==============================================

        # Other state
        self.cost_per_epoch = np.zeros((self.epoch,))

    def get(self):
        """Getter for the model parameters."""
        return self.w_vec

    def _QNN_output(self, x_vec, omega_vec):
        """
        Return the probability of measuring the |1> state of the classifier qubit.

        Params:
            x_vec     : length-2 array of inputs for one sample
            omega_vec : length-4 array of model parameters
        """
        qc = self.qc
        shots = self.shots

        # Classical register
        c = qc.cregs[0]

        # Parameter binding
        parameters = qc.parameters
        param_values = np.hstack((omega_vec, x_vec))
        parameter_values = {param: val for param, val in zip(parameters, param_values)}
        bound_qc = qc.assign_parameters(parameter_values)

        # Probabilities via measurement
        bases, probs = qf.Measure(bound_qc, c, shots=shots)
        p0, p1 = probs
        return p1  # probability of |1>

    def _cost_function(self, p1, d_class):
        """
        Cost of a single target/prediction pair using squared error.
        """
        return 0.5 * (d_class - p1) ** 2

    def _live_misclassification_detection(self, p1, d_class):
        """
        Return True if prediction (rounded p1) != d_class; else False.
        """
        prediction = np.round(p1)
        return prediction != d_class

    def _cost_function_gradient(self, x_vec, omega_vec, d_class):
        """
        Compute gradient of cost w.r.t. parameters in one forward evaluation.
        Returns:
            cost, misclassification_flag, dC/dw (length-4 array)
        """
        x0, x1 = x_vec
        w0, w1, w2, w3 = omega_vec

        # Phases of eigenvalues of U
        alpha0 = x0 * w0 + x1 * w2
        alpha1 = x0 * w0 + x1 * w3
        alpha2 = x0 * w1 + x1 * w2
        alpha3 = x0 * w1 + x1 * w3

        # ∂P/∂wk
        dP_dw0 = (x0 / 8.0) * (np.sin(alpha0) + np.sin(alpha1))
        dP_dw1 = (x0 / 8.0) * (np.sin(alpha2) + np.sin(alpha3))
        dP_dw2 = (x1 / 8.0) * (np.sin(alpha0) + np.sin(alpha2))
        dP_dw3 = (x1 / 8.0) * (np.sin(alpha1) + np.sin(alpha3))

        # Forward pass
        p1 = self._QNN_output(x_vec, omega_vec)
        cost = self._cost_function(p1, d_class)
        misclassification = self._live_misclassification_detection(p1, d_class)

        # Chain rule
        dC_dP = -(d_class - p1)
        dC_dw = dC_dP * np.array([dP_dw0, dP_dw1, dP_dw2, dP_dw3])

        return cost, misclassification, dC_dw

    def train(self):
        """
        Run gradient descent for `epoch` iterations and print status.
        """
        x0_train = self.x0_train
        x1_train = self.x1_train
        binary_targets_train = self.binary_targets_train
        w_vec = self.w_vec
        lr = self.lr
        epoch = self.epoch
        cost_per_epoch = self.cost_per_epoch

        s = len(x0_train)  # number of training samples

        for k in range(epoch):
            total_cost = 0.0
            num_misclassifications = 0

            for i in range(s):
                d_class = binary_targets_train[i]
                x_vec = [x0_train[i], x1_train[i]]

                cost, misclassification, dC_dw = self._cost_function_gradient(x_vec, w_vec, d_class)

                # Gradient descent update
                w_vec -= (lr / s) * dC_dw

                total_cost += cost / s
                if misclassification:
                    num_misclassifications += 1

            cost_per_epoch[k] = total_cost

            # Epoch log
            print("============================================================")
            print(f"Epoch {k + 1}")
            print("Cost Function : ", total_cost)
            print("Model Error   : ", 100 * num_misclassifications / s, "%")
            print("omega_vec = ", w_vec)
            print("============================================================\n")

        # Save updated params
        self.w_vec = w_vec

    def confusion_matrix(self, **kwargs):
        """
        Plot confusion matrix (bar) + test scatter with color-coded outcomes.
        Returns a dataframe with Accuracy, Precision, Recall (TPR), Specificity, FPR.

        kwargs:
            xlabel   : x-axis label for scatter (default 'x')
            ylabel   : y-axis label for scatter (default 'y')
            vertical : if True, stack plots vertically; else horizontally
        """
        xlabel = kwargs.get("xlabel", "x")
        ylabel = kwargs.get("ylabel", "y")
        vertical_bool = kwargs.get("vertical", False)

        w_vec = self.w_vec
        x0_test = self.x0_test
        x1_test = self.x1_test
        binary_targets_test = self.binary_targets_test

        num_data = len(x0_test)

        TP = TN = FP = FN = 0
        prediction_record = []

        # Evaluate test samples
        for i in range(num_data):
            prob1 = self._QNN_output([x0_test[i], x1_test[i]], w_vec)
            prediction = int(np.round(prob1))
            d_class = int(binary_targets_test[i])

            if prediction == d_class:
                if prediction == 0:
                    TN += 1
                    prediction_record.append("red")
                else:
                    TP += 1
                    prediction_record.append("lime")
            else:
                if prediction == 0:
                    FN += 1
                    prediction_record.append("orange")
                else:
                    FP += 1
                    prediction_record.append("green")

        # Bar chart data
        confusion_labels = ["True Positive", "False Positive", "False Negative", "True Negative"]
        confusion_outputs = [TP, FP, FN, TN]

        # Layout
        if vertical_bool:
            fig, axs = plt.subplots(2, 1, figsize=(6, 10))
        else:
            fig, axs = plt.subplots(1, 2, figsize=(12, 5))

        # Plot 1: Confusion Matrix bars
        axs[0].set_title("Confusion Matrix on Test Data")
        axs[0].tick_params(axis="x", rotation=35)
        axs[0].set_ylabel("Occurrences")
        bars = axs[0].bar(confusion_labels, confusion_outputs, color=["lime", "green", "orange", "red"])
        for bar, count in zip(bars, confusion_outputs):
            axs[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(count),
                        ha="center", va="bottom")

        # Plot 2: Test data scatter
        axs[1].set_title("Test Data Assignment")
        axs[1].scatter(x0_test, x1_test, marker="o", edgecolor="black", c=prediction_record)
        axs[1].set_xlabel(xlabel)
        axs[1].set_ylabel(ylabel)

        plt.tight_layout()
        plt.show()

        # Metrics (safe against zero division)
        accuracy = _safe_div(TP + TN, num_data if num_data != 0 else 1)
        precision = _safe_div(TP, TP + FP)
        recall_TPR = _safe_div(TP, TP + FN)
        specificity = _safe_div(TN, TN + FP)
        FPR = 1.0 - specificity

        data = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall (TPR)": recall_TPR,
            "Specificity": specificity,
            "False Positive Rate": FPR,
        }
        df = pd.DataFrame(data, index=["metrics"])
        display(df)
        return df

    def learning_graph(self):
        """Plot objective function vs. epoch."""
        epoch = self.epoch
        cost_per_epoch = self.cost_per_epoch
        lr = self.lr

        epoch_array = np.arange(1, epoch + 1, 1)

        plt.figure(figsize=(5, 4))
        plt.title(f"Cost Function vs Epoch for lr = {lr}")
        plt.xlabel("Epoch")
        plt.ylabel("Cost Function")
        plt.plot(epoch_array, cost_per_epoch)
        plt.tight_layout()
        plt.show()
