import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load data
data = pd.read_csv("data.csv")

st.set_page_config(page_title="Student Score Predictor")

st.title("🎓 Student Score Prediction App")
st.markdown("Predict student exam scores using Machine Learning")

# ----- USER INPUT -----
hours = st.slider("📘 Hours Studied", 0, 12, 5)
attendance = st.slider("🏫 Attendance (%)", 50, 100, 75)

if st.button("Predict Score"):
    input_data = np.array([[hours, attendance]])
    prediction = model.predict(input_data)
    st.success(f"📊 Predicted Score: **{prediction[0]:.2f}**")

st.divider()

# ----- VISUALIZATIONS -----
st.subheader("📈 Data Visualizations")

# Hours vs Score
fig1, ax1 = plt.subplots()
ax1.scatter(data["Hours_Studied"], data["Score"])
ax1.set_xlabel("Hours Studied")
ax1.set_ylabel("Score")
ax1.set_title("Hours Studied vs Score")
st.pyplot(fig1)

# Attendance vs Score
fig2, ax2 = plt.subplots()
ax2.scatter(data["Attendance"], data["Score"])
ax2.set_xlabel("Attendance (%)")
ax2.set_ylabel("Score")
ax2.set_title("Attendance vs Score")
st.pyplot(fig2)
