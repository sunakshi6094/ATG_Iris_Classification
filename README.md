# Iris Flower Classification Using Machine Learning

## Project Overview
This project uses Machine Learning to classify Iris flowers into three species based on their physical measurements.

The three species are:
- Setosa
- Versicolor
- Virginica

## Dataset
The Iris dataset contains 150 samples with four features:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Machine Learning Models
1. Logistic Regression
2. Random Forest Classifier

## Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 96.67% |
| Random Forest | 90.00% |

## Visualizations
- Iris Pairplot
- Confusion Matrix

## Prediction
The trained Logistic Regression model is saved as `iris_model.pkl` and can predict the species of a new flower using its measurements.

## How to Run

Install dependencies:

`pip install -r requirements.txt`

Run the project:

`python main.py`

## Conclusion
The Logistic Regression model achieved 96.67% accuracy on the test dataset and performed better than Random Forest for this train-test split.

**Internship Project – AI Tech Gen Technologies**