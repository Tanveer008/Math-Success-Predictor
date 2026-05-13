import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Reaz Public School Analytics", layout="wide")

base_path = r'C:\Users\user\Desktop\Project\school project'
model_path = os.path.join(base_path, 'models', 'math_score_model.pkl')
data_path = os.path.join(base_path, 'student_data.csv')

def load_data():
    if os.path.exists(model_path) and os.path.exists(data_path):
        return joblib.load(model_path), pd.read_csv(data_path)
    return None, None

model, df = load_data()

if model is None:
    st.error("⚠️ Files not found.")
    st.stop()

st.title("📊 Reaz Public School: Math Predictor")
st.markdown("---")

# Layout with columns
col_input, col_viz = st.columns([1, 2])

with col_input:
    st.header("Student Parameters")
    att = st.slider("Attendance %", 60, 100, 85)
    study = st.slider("Study Hours", 0, 25, 10)
    prev = st.slider("Previous Score", 0, 100, 75)
    
    features = pd.DataFrame([[att, study, prev]], 
                           columns=['Attendance_Rate', 'Weekly_Study_Hours', 'Previous_Score'])
    prediction = model.predict(features)[0]
    
    st.metric("Predicted Final Score", f"{prediction:.2f}")

with col_viz:
    st.header("Correlation Analysis")
    fig, ax = plt.subplots()
    sns.regplot(x='Weekly_Study_Hours', y='Final_Math_Score', data=df, 
                scatter_kws={'alpha':0.3}, line_kws={'color':'red'}, ax=ax)
    ax.set_title("Impact of Study Hours on Math Scores")
    st.pyplot(fig)

st.markdown("---")
st.write("This tool uses **Linear Regression** to predict student outcomes based on historical school data.")