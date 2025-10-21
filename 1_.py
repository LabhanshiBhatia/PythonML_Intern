import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Load dataset
data = pd.read_csv("data.csv")
print(data.head())
data.info()

# Drop unnecessary columns
data.drop(['Unnamed: 32', 'id'], axis=1, inplace=True)

# Encode diagnosis column
data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})

# Split features and target
y = data['diagnosis'].values
x_data = data.drop(['diagnosis'], axis=1)

# Normalize features
x = (x_data - x_data.min()) / (x_data.max() - x_data.min())

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.15, random_state=42)

# Transpose for custom implementation
x_train = x_train.T
x_test = x_test.T
y_train = y_train.reshape(1, -1)
y_test = y_test.reshape(1, -1)

print("x train: ", x_train.shape)
print("x test: ", x_test.shape)
print("y train: ", y_train.shape)
print("y test: ", y_test.shape)


# Initialize weights and bias
def initialize_weights_and_bias(dimension):
    w = np.random.randn(dimension, 1) * 0.01
    b = 0.0
    return w, b

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Forward and backward propagation
def forward_backward_propagation(w, b, x_train, y_train):
    m = x_train.shape[1]
    z = np.dot(w.T, x_train) + b
    y_head = sigmoid(z)

    epsilon = 1e-8  # to avoid log(0)
    cost = (-1 / m) * np.sum(
        y_train * np.log(y_head + epsilon) + (1 - y_train) * np.log(1 - y_head + epsilon)
    )

    dw = (1 / m) * np.dot(x_train, (y_head - y_train).T)
    db = (1 / m) * np.sum(y_head - y_train)

    gradients = {"derivative_weight": dw, "derivative_bias": db}
    return cost, gradients

# Update weights
def update(w, b, x_train, y_train, learning_rate, num_iterations):
    costs = []

    for i in range(num_iterations):
        cost, gradients = forward_backward_propagation(w, b, x_train, y_train)
        w -= learning_rate * gradients["derivative_weight"]
        b -= learning_rate * gradients["derivative_bias"]

        if i % 100 == 0:
            costs.append(cost)
            print(f"Cost after iteration {i}: {cost}")

    parameters = {"weight": w, "bias": b}
    return parameters, gradients, costs

# Predict function
def predict(w, b, x):
    z = sigmoid(np.dot(w.T, x) + b)
    return (z > 0.5).astype(int)

# Main model function
def logistic_regression(x_train, y_train, x_test, y_test, learning_rate=0.01, num_iterations=1000):
    dimension = x_train.shape[0]
    w, b = initialize_weights_and_bias(dimension)
    parameters, gradients, costs = update(w, b, x_train, y_train, learning_rate, num_iterations)

    y_prediction_train = predict(parameters["weight"], parameters["bias"], x_train)
    y_prediction_test = predict(parameters["weight"], parameters["bias"], x_test)

    train_accuracy = 100 - np.mean(np.abs(y_prediction_train - y_train)) * 100
    test_accuracy = 100 - np.mean(np.abs(y_prediction_test - y_test)) * 100

    print(f"\n✅ Train accuracy: {train_accuracy:.2f}%")
    print(f"✅ Test accuracy: {test_accuracy:.2f}%")

    return parameters, y_prediction_train, y_prediction_test, costs

# Train model
parameters, y_pred_train, y_pred_test, costs = logistic_regression(
    x_train, y_train, x_test, y_test, learning_rate=0.01, num_iterations=1000
)

# Plot cost
def plot_costs(costs):
    plt.plot(costs)
    plt.xlabel("Iterations (x100)")
    plt.ylabel("Cost")
    plt.title("Cost Reduction over Iterations")
    plt.grid(True)
    plt.show()

plot_costs(costs)

# Evaluate with confusion matrix & classification report
print("\n📊 Confusion Matrix (Test Data):")
print(confusion_matrix(y_test.flatten(), y_pred_test.flatten()))

print("\n📋 Classification Report (Test Data):")
print(classification_report(y_test.flatten(), y_pred_test.flatten()))

# Predict a single example from test set
def predict_single_sample(x_sample, w, b):
    x_sample = x_sample.reshape(-1, 1)
    z = sigmoid(np.dot(w.T, x_sample) + b)
    prediction = 1 if z > 0.5 else 0
    confidence = z[0][0]
    return prediction, confidence


# Test single prediction
index = 0
sample = x_test[:, index]
prediction, confidence = predict_single_sample(sample, parameters["weight"], parameters["bias"])
print(f"\n🔍 Sample #{index} Prediction: {'Malignant' if prediction == 1 else 'Benign'} ({confidence * 100:.2f}% confidence)")

np.save("weights.npy", parameters["weight"])
np.save("bias.npy", parameters["bias"])