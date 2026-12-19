# Task 1: Iris Flower Classification

from sklearn.datasets import load_iris
import pandas as pd

# Load dataset
iris = load_iris()

# Convert dataset into DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add target column
df["species"] = iris.target

# Display dataset
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nSpecies Names:")
print(iris.target_names)
print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nSpecies Distribution:")
print(df["species"].value_counts())
import matplotlib.pyplot as plt
import seaborn as sns

# Convert species numbers into names
df["species_name"] = df["species"].map({
    0: "setosa",
    1: "versicolor",
    2: "virginica"
})

# Pairplot
sns.pairplot(df, hue="species_name")
plt.savefig("iris_pairplot.png")
plt.show()
from sklearn.model_selection import train_test_split

# Separate features and target
X = iris.data
y = iris.target

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Initialize models
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# Train and evaluate models
for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n{name}")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    from sklearn.metrics import confusion_matrix, classification_report

# Best Model
best_model = models["Logistic Regression"]

# Predictions
y_pred = best_model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="YlGnBu",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Iris Classification - Confusion Matrix")

plt.savefig("confusion_matrix.png")
plt.show()

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
import joblib

# Save trained model
joblib.dump(best_model, "iris_model.pkl")

print("\nModel saved successfully!")
# Test with new flower measurements

new_flower = [[5.1, 3.5, 1.4, 0.2]]

# Load saved model
loaded_model = joblib.load("iris_model.pkl")

# Predict species
prediction = loaded_model.predict(new_flower)

predicted_species = iris.target_names[prediction[0]]

print("\nNew Flower Prediction:")
print("Predicted Species:", predicted_species)