import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from collections import defaultdict

MODEL_FILE = 'final_placement_model.pkl'

FEATURE_ORDER = [
    'Gender', 'SSC%', 'HSC%', 'HSC_Stream', 'Degree', 'Degree%', 
    'WorkExp', 'CGPA', 'MBA_Spec', 'MBA%', 'Backlogs', 
    'Python', 'C++', 'Java', 'SQL', 'HTML', 'React', 
    'Communication', 'ProblemSolving'
]

HSC_STREAM_MAPPING = {'Science': 2, 'Commerce': 1, 'Arts': 0}
DEGREE_MAPPING = {'B.Tech': 1, 'B.Com': 0, 'Others': 2}
MBA_SPEC_MAPPING = {'Finance': 0, 'Marketing': 1}
GENDER_MAPPING = {'Male': 1, 'Female': 0}
WORKEXP_MAPPING = {'Yes': 1, 'No': 0}

@st.cache_resource
def load_resources():
    try:
        model = joblib.load(MODEL_FILE)
    except FileNotFoundError:
        st.error(f"Error: Model file '{MODEL_FILE}' not found. Please run app.py first.")
        return None, None
    return model, StandardScaler()

model, mock_scaler = load_resources()

st.set_page_config(page_title="Placement Prediction App", layout="wide")
st.title("🎓 College Placement Prediction")
st.markdown("Use the controls below to input a candidate's profile and predict their placement probability.")

if model is None:
    st.stop()

input_data = {}
col1, col2, col3 = st.columns(3)

with col1:
    st.header("Academic Scores")
    input_data['SSC%'] = st.number_input("SSC/10th Percentage (%)", min_value=0.0, max_value=100.0, value=75.0, step=0.1)
    input_data['HSC%'] = st.number_input("HSC/12th Percentage (%)", min_value=0.0, max_value=100.0, value=70.0, step=0.1)
    input_data['CGPA'] = st.number_input("B.Tech/Degree CGPA (0-10)", min_value=0.0, max_value=10.0, value=8.5, step=0.1)
    input_data['Degree%'] = st.number_input("Degree Percentage (%)", min_value=0.0, max_value=100.0, value=72.0, step=0.1)
    input_data['MBA%'] = st.number_input("MBA Percentage (%)", min_value=0.0, max_value=100.0, value=65.0, step=0.1)
    input_data['Backlogs'] = st.number_input("Number of Backlogs", min_value=0, max_value=10, value=0, step=1)

with col2:
    st.header("Categorical & Soft Skills")
    gender_input = st.selectbox("Gender", list(GENDER_MAPPING.keys()))
    input_data['Gender'] = GENDER_MAPPING[gender_input]
    stream_input = st.selectbox("HSC Stream", list(HSC_STREAM_MAPPING.keys()))
    input_data['HSC_Stream'] = HSC_STREAM_MAPPING[stream_input]
    degree_input = st.selectbox("Degree Type", list(DEGREE_MAPPING.keys()))
    input_data['Degree'] = DEGREE_MAPPING[degree_input]
    workexp_input = st.selectbox("Previous Work Experience", list(WORKEXP_MAPPING.keys()))
    input_data['WorkExp'] = WORKEXP_MAPPING[workexp_input]
    mba_spec_input = st.selectbox("MBA Specialization", list(MBA_SPEC_MAPPING.keys()))
    input_data['MBA_Spec'] = MBA_SPEC_MAPPING[mba_spec_input]
    input_data['Communication'] = st.slider("Communication Skill (1-10)", min_value=1, max_value=10, value=7)
    input_data['ProblemSolving'] = st.slider("Problem Solving Skill (1-10)", min_value=1, max_value=10, value=8)

with col3:
    st.header("Technical Skills (Binary)")
    st.markdown("Check the boxes for skills the candidate possesses.")
    input_data['Python'] = st.checkbox("Python", value=True)
    input_data['C++'] = st.checkbox("C++", value=False)
    input_data['Java'] = st.checkbox("Java", value=True)
    input_data['SQL'] = st.checkbox("SQL", value=True)
    input_data['HTML'] = st.checkbox("HTML", value=False)
    input_data['React'] = st.checkbox("React", value=False)
    for key in ['Python', 'C++', 'Java', 'SQL', 'HTML', 'React']:
        input_data[key] = int(input_data[key])

def generate_suggestions(inputs):
    suggestions = []
    tech_skills = ['Python', 'C++', 'Java', 'SQL', 'HTML', 'React']
    missing_tech = [skill for skill in tech_skills if inputs.get(skill, 0) == 0]
    academic_flags = []
    if inputs.get('CGPA', 0) < 7.0:
        academic_flags.append("CGPA")
    if inputs.get('Degree%', 0) < 65:
        academic_flags.append("Degree%")
    if inputs.get('HSC%', 0) < 60:
        academic_flags.append("HSC%")
    if inputs.get('SSC%', 0) < 60:
        academic_flags.append("SSC%")
    if inputs.get('Backlogs', 0) > 0:
        academic_flags.append("Backlogs")
    if inputs.get('MBA%', 0) and inputs.get('MBA%', 0) < 60:
        academic_flags.append("MBA%")
    if academic_flags:
        suggestions.append("Improve academic metrics where possible: focus on clearing backlogs, retake or improve semesters if feasible, and take targeted revision or certification courses to boost weak subjects (e.g., domain-specific courses, MOOCs).")
    if missing_tech:
        top_three = missing_tech[:3]
        suggestions.append(f"Learn and build projects with technical skills you lack: start with {', '.join(top_three)}. Build 1–2 small projects and upload them to GitHub to show hands-on experience.")
    soft_needs = []
    if inputs.get('Communication', 0) <= 5:
        soft_needs.append("communication")
    if inputs.get('ProblemSolving', 0) <= 6:
        soft_needs.append("problem solving / algorithms")
    if soft_needs:
        suggestions.append("Improve soft and cognitive skills: practice mock interviews, participate in group discussions, take communication workshops, and solve coding problems daily on platforms like LeetCode or HackerRank.")
    if inputs.get('WorkExp', 0) == 0:
        suggestions.append("Gain practical experience: apply for internships, part-time roles, freelancing, or contribute to open-source to gain real-world exposure and projects to discuss during interviews.")
    if not suggestions:
        suggestions.append("Even though the model predicted 'Not Placed', your profile has several strengths. Focus on interview practice, resume polishing, and targeted project work to convert chances into offers.")
    suggestions.append("Other actionable tips: tailor your resume to each job, practice common interview questions, network with alumni/recruiters, prepare a 1-minute elevator pitch, and keep a repository of 2–3 polished projects.")
    return suggestions

st.markdown("---")

if st.button("Predict Placement Status"):
    try:
        input_df = pd.DataFrame([input_data])[FEATURE_ORDER]
    except Exception as e:
        st.error(f"Error preparing data: {e}. Check input fields.")
        st.stop()
    num_cols_to_scale = ['SSC%', 'HSC%', 'Degree%', 'CGPA', 'MBA%', 'Backlogs']
    df_to_scale = input_df[num_cols_to_scale].copy()
    input_df[num_cols_to_scale] = mock_scaler.fit_transform(df_to_scale)
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0]
    st.subheader("Prediction Result")
    if prediction[0] == 1:
        st.success(f"**Prediction: PLACED!**")
        st.balloons()
        st.markdown(f"**Confidence (Placed):** `{probability[1]:.2f}`")
        st.markdown(f"**Confidence (Not Placed):** `{probability[0]:.2f}`")
    else:
        st.error(f"**Prediction: NOT PLACED.**")
        st.markdown(f"**Confidence (Placed):** `{probability[1]:.2f}`")
        st.markdown(f"**Confidence (Not Placed):** `{probability[0]:.2f}`")
        suggestions = generate_suggestions(input_data)
        st.markdown("### Suggested Actions (you can do these now to improve hiring chances):")
        for idx, s in enumerate(suggestions, 1):
            st.markdown(f"{idx}. {s}")
