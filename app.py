# Student Performance Prediction System
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["study_hours", "attendance", "previous_marks", "sleep_hours", "assignments_done"]

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")


@st.cache_resource
def train():
    # 1. Data padho
    data = pd.read_csv("students.csv")
    # 2. 80% data se sikhao, 20% se test karo
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data["final_marks"], test_size=0.2, random_state=42)
    # 3. Linear Regression model train karo
    model = LinearRegression().fit(X_train, y_train)
    # 4. Model kitna sahi hai, check karo
    pred = model.predict(X_test)
    return data, model, r2_score(y_test, pred), mean_absolute_error(y_test, pred)


data, model, r2, mae = train()

st.title("🎓 Student Performance Predictor")
st.write("Apni details daalo aur final marks ka andaza dekho.")

hours = st.slider("Study hours per day", 1.0, 10.0, 5.0, 0.5)
attendance = st.slider("Attendance (%)", 50, 100, 75)
previous = st.slider("Previous exam marks", 35, 95, 60)
sleep = st.slider("Sleep hours per day", 4.0, 9.0, 7.0, 0.5)
assignments = st.slider("Assignments completed (out of 10)", 3, 10, 7)

if st.button("Predict marks", type="primary"):
    row = pd.DataFrame([[hours, attendance, previous, sleep, assignments]], columns=FEATURES)
    marks = max(0.0, min(100.0, model.predict(row)[0]))
    st.metric("Predicted final marks", f"{marks:.1f} / 100")
    if marks >= 75:
        st.success("Performance: Good")
    elif marks >= 50:
        st.warning("Performance: Average")
    else:
        st.error("Performance: Needs improvement")

st.subheader("Model accuracy")
left, right = st.columns(2)
left.metric("R² score", f"{r2:.2f}")
right.metric("Average error (marks)", f"{mae:.1f}")

st.subheader("Study hours vs final marks")
st.scatter_chart(data, x="study_hours", y="final_marks")

with st.expander("Dataset (sample data)"):
    st.dataframe(data.head(20))
