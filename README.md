<H3>Name : Arunkumar S</H3>
<H3>REGISTER NO. :  21222420024</H3>
<H3>EX. NO.6</H3>
<H3>DATE:03/12/26</H3>
<H1 ALIGN =CENTER>Heart attack prediction using MLP</H1>
<H3>Aim:</H3>  To construct a  Multi-Layer Perceptron to predict heart attack using Python
<H3>Algorithm:</H3>
Step 1:Import the required libraries: numpy, pandas, MLPClassifier, train_test_split, StandardScaler, accuracy_score, and matplotlib.pyplot.<BR>
Step 2:Load the heart disease dataset from a file using pd.read_csv().<BR>
Step 3:Separate the features and labels from the dataset using data.iloc values for features (X) and data.iloc[:, -1].values for labels (y).<BR>
Step 4:Split the dataset into training and testing sets using train_test_split().<BR>
Step 5:Normalize the feature data using StandardScaler() to scale the features to have zero mean and unit variance.<BR>
Step 6:Create an MLPClassifier model with desired architecture and hyperparameters, such as hidden_layer_sizes, max_iter, and random_state.<BR>
Step 7:Train the MLP model on the training data using mlp.fit(X_train, y_train). The model adjusts its weights and biases iteratively to minimize the training loss.<BR>
Step 8:Make predictions on the testing set using mlp.predict(X_test).<BR>
Step 9:Evaluate the model's accuracy by comparing the predicted labels (y_pred) with the actual labels (y_test) using accuracy_score().<BR>
Step 10:Print the accuracy of the model.<BR>
Step 11:Plot the error convergence during training using plt.plot() and plt.show().<BR>
<H3>Program: </H3>

```

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# 1. Load dataset
data = pd.read_csv("liver_disease_mlp_multiclass.csv")

# 2. Remove Patient ID
data = data.drop("Patient_ID", axis=1)

# 3. Separate input and output
X = data.drop("Liver_Risk_Category", axis=1)
y = data["Liver_Risk_Category"]

# 4. Encode target labels
le = LabelEncoder()
y = le.fit_transform(y)

# 5. Identify categorical columns
categorical = ["Gender", "Alcohol_Use", "Diabetes"]

numerical = [
    col for col in X.columns
    if col not in categorical
]

# 6. Preprocessing
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical),
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     categorical)
])

# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8. Create MLP model
model = Pipeline([
    ("preprocessing", preprocessor),

    ("mlp", MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=1500,
        early_stopping=False,
        random_state=42
    ))
])

# 9. Train model
model.fit(X_train, y_train)

# 10. Prediction
y_pred = model.predict(X_test)

# 11. Accuracy
print("MLP Accuracy:",
      accuracy_score(y_test, y_pred) * 100, "%")

# 12. Classification report
print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(le.classes_)),
    target_names=le.classes_,
    zero_division=0
))

# 13. Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(le.classes_))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=le.classes_
)

disp.plot(cmap="Blues", xticks_rotation=45)
plt.title("Liver Disease Prediction Using MLP")
plt.show()

# 14. Loss Curve
mlp = model.named_steps["mlp"]

plt.plot(mlp.loss_curve_)
plt.title("MLP Training Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.show()

# 15. Sample prediction
new_patient = pd.DataFrame([{
    "Age": 45,
    "Gender": "Male",
    "BMI": 27.5,
    "ALT": 45,
    "AST": 38,
    "Bilirubin": 0.8,
    "Albumin": 4.0,
    "Platelet_Count": 230,
    "Alkaline_Phosphatase": 100,
    "Alcohol_Use": "Occasional",
    "Diabetes": "No"
}])

prediction = model.predict(new_patient)

print("\nPredicted Liver Risk:",
      le.inverse_transform(prediction)[0])

```

<H3>Output:</H3>

<img width="774" height="611" alt="image" src="https://github.com/user-attachments/assets/699a36f1-5031-4a23-951d-35c9369bf407" />


<H3>Results:</H3>
Thus, an ANN with MLP is constructed and trained to predict the heart attack using python.
