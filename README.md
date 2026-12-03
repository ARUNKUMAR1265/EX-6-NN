<H3>ENTER YOUR NAME Arunkumar S</H3>
<H3>ENTER YOUR REGISTER NO.212224230024 </H3>
<H3>EX. NO.6</H3>
<H3>DATE: 03/12/2026</H3>
<H1 ALIGN =CENTER>Diabetes prediction using MLP</H1>
<H3>Aim:</H3>  To construct a  Multi-Layer Perceptron to predict diabetes using Python
<H3>Algorithm:</H3>
Step 1:Import the required libraries: numpy, pandas, MLPClassifier, train_test_split, StandardScaler, accuracy_score, and matplotlib.pyplot.<BR>
Step 2:Load the Diabetes  disease dataset from a file using pd.read_csv().<BR>
Step 3:Separate the features and labels from the dataset using data. iloc values for features (X) and data.iloc[:, -1].values for labels (y).<BR>
Step 4:Split the dataset into training and testing sets using train_test_split().<BR>
Step 5:Normalize the feature data using StandardScaler() to scale the features to have zero mean and unit variance.<BR>
Step 6:Create an MLPClassifier model with the desired architecture and hyperparameters, such as hidden_layer_sizes, max_iter, and random_state.<BR>
Step 7:Train the MLP model on the training data using mlp.fit(X_train, y_train). The model adjusts its weights and biases iteratively to minimize the training loss.<BR>
Step 8:Make predictions on the testing set using mlp.predict(X_test).<BR>
Step 9:Evaluate the model's accuracy by comparing the predicted labels (y_pred) with the actual labels (y_test) using accuracy_score().<BR>
Step 10:Print the accuracy of the model.<BR>
Step 11:Plot the error convergence during training using plt.plot() and plt.show().<BR>
<H3>Program: </H3>

```python

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

diabetes_data = pd.read_csv('/content/diabetes_prediction_dataset.csv')

diabetes_data = pd.get_dummies(diabetes_data, columns=['gender', 'smoking_history'], drop_first=True)

X = diabetes_data.drop('diabetes', axis=1)
y = diabetes_data['diabetes']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
training_loss = mlp.fit(X_train_scaled, y_train).loss_curve_

y_pred = mlp.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print("=== MLP Classifier Performance on Diabetes Dataset ===")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nConfusion Matrix:")
print(conf_matrix)
print("\nClassification Report:")
print(classification_rep)

plt.figure(figsize=(8, 5))
plt.plot(training_loss, color='blue', linewidth=2)
plt.title('MLP Training Loss Convergence (Diabetes Dataset)')
plt.xlabel('Iterations')
plt.ylabel('Training Loss')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()
```

<H3>Output:</H3>

<img width="636" height="304" alt="image" src="https://github.com/user-attachments/assets/6da27a1b-dc4e-4313-a53a-d7c86c938f78" />

<img width="700" height="470" alt="download" src="https://github.com/user-attachments/assets/0ef76415-5af0-4684-b090-5ad868a5c555" />

<H3>Results:</H3>
Thus, an ANN with an MLP is constructed and trained to predict diabetes  using Python.
