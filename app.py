
import streamlit as st
import joblib

st.set_page_config(page_title="Iris Flower Classification", page_icon="🌸")

model = joblib.load("iris_model.pkl")

st.title("🌸 Iris Flower Classification")
st.write("Predict the species of an Iris flower using Machine Learning.")

st.subheader("Enter Flower Measurements")

sepal_length = st.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1)
sepal_width = st.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5)
petal_length = st.number_input("Petal Length (cm)", 0.0, 10.0, 1.4)
petal_width = st.number_input("Petal Width (cm)", 0.0, 10.0, 0.2)

if st.button("Predict Species"):
    prediction = model.predict([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    species = ["Setosa", "Versicolor", "Virginica"]
    st.success(f"Predicted Species: {species[prediction[0]]}")
