import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from tensorflow.keras.models import load_model

# --- Page Config ---
st.set_page_config(
    page_title="EduPulse CQI | BUBT Career Guide",
    page_icon="🎓",
    layout="wide"
)

# --- Load Artifacts (Cached for fast reload) ---
@st.cache_resource
def load_artifacts():
    model_path = "edupulse_mlp.h5" if os.path.exists("edupulse_mlp.h5") else "edupulse_mlp.keras"
    model = load_model(model_path, compile=False)
    scaler = joblib.load("scaler.pkl")
    return model, scaler

@st.cache_resource
def build_fuzzy_system():
    cgpa_f = ctrl.Antecedent(np.arange(3.0, 4.05, 0.05), 'cgpa')
    ai_f = ctrl.Antecedent(np.arange(0, 17, 1), 'ai_score')
    readiness = ctrl.Consequent(np.arange(0, 101, 1), 'readiness')

    cgpa_f['low'] = fuzz.trapmf(cgpa_f.universe, [3.0, 3.0, 3.45, 3.60])
    cgpa_f['medium'] = fuzz.trimf(cgpa_f.universe, [3.50, 3.70, 3.85])
    cgpa_f['high'] = fuzz.trapmf(cgpa_f.universe, [3.75, 3.90, 4.0, 4.0])

    ai_f['none'] = fuzz.trimf(ai_f.universe, [0, 0, 2])
    ai_f['high'] = fuzz.trapmf(ai_f.universe, [2, 10, 16, 16])

    readiness['other'] = fuzz.trimf(readiness.universe, [0, 20, 45])
    readiness['it_dev'] = fuzz.trimf(readiness.universe, [40, 65, 85])
    readiness['ai_res'] = fuzz.trimf(readiness.universe, [75, 90, 100])

    rule1 = ctrl.Rule(ai_f['high'], readiness['ai_res'])
    rule2 = ctrl.Rule(ai_f['none'] & (cgpa_f['high'] | cgpa_f['medium']), readiness['it_dev'])
    rule3 = ctrl.Rule(ai_f['none'] & cgpa_f['low'], readiness['other'])

    return ctrl.ControlSystem([rule1, rule2, rule3])

# --- Header ---
st.title("🎓 EduPulse CQI — Interactive Student Career Guide")
st.caption("B.Sc. (Engg.) in CSE | Bangladesh University of Business & Technology (BUBT) • BAETE CQI Analytics")
st.divider()

# Check if model files exist
if not (os.path.exists("edupulse_mlp.h5") or os.path.exists("edupulse_mlp.keras")) or not os.path.exists("scaler.pkl"):
    st.error("Model files (`edupulse_mlp.h5` and `scaler.pkl`) not found! Kaggle `/kaggle/working/` theke download kore ei folder-e rakho.")
    st.stop()

model, scaler = load_artifacts()
fuzzy_ctrl = build_fuzzy_system()

# --- Grade Options & Mapping ---
CORE_GRADES = ["A+", "A", "A-", "B+"]
ELECTIVE_GRADES = ["Not Taken", "A+", "A", "A-", "B+"]
GRADE_MAP = {"A+": 4.00, "A": 3.75, "A-": 3.50, "B+": 3.25, "Not Taken": 0.0}

CAREER_INFO = {
    0: {
        "title": "Higher Studies Abroad (AI Research / Specialist)",
        "desc": "Strong specialization in the AI Major track (NN, PR, DM, ML). Ideal for global M.Sc./Ph.D. programs and AI-focused R&D careers.",
        "badge": "🌍 Global AI & Research Track"
    },
    1: {
        "title": "Software Developer (IT Industry)",
        "desc": "Solid Software or Networking Major background paired with a strong CGPA (≥ A). Well-positioned for software engineering roles in leading IT companies.",
        "badge": "💻 Core IT & Engineering Track"
    },
    2: {
        "title": "Other Disciplines (Govt. Job / Business / General)",
        "desc": "Current CGPA falls below the A (3.75) threshold. Consider BCS/Government services, tech-enabled business, entrepreneurship, or targeted skill certifications.",
        "badge": "📊 Alternative & Diverse Career Track"
    }
}

# --- Input Form ---
with st.form("student_input_form"):
    st.subheader("1. Core CSE Courses")
    c1, c2, c3, c4 = st.columns(4)
    cpp = c1.selectbox("C++", CORE_GRADES, index=1)
    java = c2.selectbox("Java", CORE_GRADES, index=1)
    algo = c3.selectbox("Algorithm (Algo)", CORE_GRADES, index=1)
    ai = c4.selectbox("Artificial Intelligence (AI)", CORE_GRADES, index=1)

    st.subheader("2. Major Elective Courses")
    st.caption("Select grades only for the courses you completed; leave others as 'Not Taken'.")

    tab_ai, tab_sw, tab_net = st.tabs(["🤖 AI Major", "🛠️ Software Major", "🌐 Networking Major"])

    with tab_ai:
        a1, a2, a3, a4 = st.columns(4)
        nn = a1.selectbox("Neural Network (NN)", ELECTIVE_GRADES)
        pr = a2.selectbox("Pattern Recognition (PR)", ELECTIVE_GRADES)
        dm = a3.selectbox("Data Mining (DM)", ELECTIVE_GRADES)
        ml = a4.selectbox("Machine Learning (ML)", ELECTIVE_GRADES)

    with tab_sw:
        s1, s2, s3 = st.columns(3)
        sdp = s1.selectbox("Software Design Pattern (SDP)", ELECTIVE_GRADES)
        sqa = s2.selectbox("Software Quality Assurance (SQA)", ELECTIVE_GRADES)
        pm = s3.selectbox("Project Management (PM)", ELECTIVE_GRADES)

    with tab_net:
        n1, n2, n3 = st.columns(3)
        crp = n1.selectbox("Cryptography (CRP)", ELECTIVE_GRADES)
        ns = n2.selectbox("Network Security (NS)", ELECTIVE_GRADES)
        wn = n3.selectbox("Wireless Networking (WN)", ELECTIVE_GRADES)

    st.subheader("3. Overall Academic Standing")
    cgpa_col, _ = st.columns([1, 2])
    cgpa = cgpa_col.selectbox("Overall CGPA Grade", CORE_GRADES, index=1)

    submitted = st.form_submit_button("🔍 Predict My Career Path", type="primary", use_container_width=True)

# --- Prediction & Output ---
if submitted:
    core_vals = [GRADE_MAP[g] for g in [cpp, java, algo, ai]]
    ai_vals = [GRADE_MAP[g] for g in [nn, pr, dm, ml]]
    sw_vals = [GRADE_MAP[g] for g in [sdp, sqa, pm]]
    net_vals = [GRADE_MAP[g] for g in [crp, ns, wn]]
    cgpa_val = GRADE_MAP[cgpa]

    # Engineered Features (exact same order as Kaggle training!)
    ai_score = sum(ai_vals)
    sw_score = sum(sw_vals)
    net_score = sum(net_vals)
    elective_count = sum(1 for v in (ai_vals + sw_vals + net_vals) if v > 0)

    if elective_count == 0:
        st.warning("Please select at least one Major Elective course from the AI, Software, or Networking tabs.")
    else:
        features = np.array([
            core_vals + ai_vals + sw_vals + net_vals +
            [cgpa_val, ai_score, sw_score, net_score, elective_count]
        ])
        features_scaled = scaler.transform(features)

        # MLP Prediction
        probs = model.predict(features_scaled, verbose=0)[0]
        pred_class = int(np.argmax(probs))
        confidence = float(probs[pred_class] * 100)

        # Fuzzy Readiness Score
        fuzzy_sim = ctrl.ControlSystemSimulation(fuzzy_ctrl)
        fuzzy_sim.input['cgpa'] = cgpa_val
        fuzzy_sim.input['ai_score'] = ai_score
        fuzzy_sim.compute()
        fuzzy_score = float(fuzzy_sim.output['readiness'])

        # Display Results
        st.divider()
        st.subheader("🎯 Career Guidance Report")

        res_col1, res_col2 = st.columns([2, 1])
        with res_col1:
            info = CAREER_INFO[pred_class]
            st.success(f"**Recommended Path:** {info['title']}")
            st.markdown(f"**{info['badge']}** — {info['desc']}")

            st.markdown("#### Confidence Breakdown (MLP Softmax Output)")
            prob_df = pd.DataFrame({
                "Career Pathway": [
                    "Higher Studies (AI)",
                    "Software Developer (IT)",
                    "Other Disciplines"
                ],
                "Probability (%)": [round(float(p) * 100, 2) for p in probs]
            })
            st.bar_chart(prob_df.set_index("Career Pathway"))

        with res_col2:
            st.metric("Model Confidence", f"{confidence:.2f}%")
            st.metric("Neuro-Fuzzy Readiness Index", f"{fuzzy_score:.1f} / 100")
            st.metric("Electives Completed", f"{elective_count} Courses")
            st.info(
                "**CQI Audit Note:** The Neuro-Fuzzy index evaluates borderline grades "
                "(e.g., A vs A-) to provide transparent, rule-based justification for BAETE reviews."
            )
