from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = Path(__file__).parent / "model.joblib"

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def validate_inputs(pclass: int, sex: str, age: float, fare: float) -> None:
    if pclass not in (1, 2, 3):
        raise ValueError("Ticket class must be 1, 2, or 3.")
    if sex not in ("female", "male"):
        raise ValueError("Sex must be 'female' or 'male'.")
    if not (0 < age <= 100):
        raise ValueError("Age must be between 1 and 100.")
    if fare < 0:
        raise ValueError("Fare cannot be negative.")


st.title("Would This Passenger Have Survived?")
st.write("Interactive ML web app built with Streamlit and a Scikit-Learn Decision Tree trained on Titanic passenger data.")

pclass = st.selectbox(
    "Ticket Class",
    options=[1, 2, 3],
    index=1,
    format_func=lambda c: {1: "1st Class (Upper)", 2: "2nd Class (Middle)", 3: "3rd Class (Lower)"}[c],
)
sex = st.radio("Sex", options=["female", "male"], horizontal=True)
age = st.slider("Age (years)", min_value=1, max_value=80, value=30)
fare = st.slider("Fare Paid (USD)", min_value=0.0, max_value=520.0, value=32.0, step=1.0)

if st.button("Predict Survival", type="primary"):
    try:
        validate_inputs(pclass, sex, age, fare)
        model = load_model()
        row = pd.DataFrame([[pclass, 1 if sex == "female" else 0, age, fare]], columns=FEATURES)
        chance = float(model.predict_proba(row)[0][1])
        pred = int(model.predict(row)[0])

        st.metric("Estimated Chance of Survival", f"{chance:.1%}")
        if pred == 1:
            st.success("Prediction: Likely Survived")
        else:
            st.info("Prediction: Likely Did Not Survive")

        st.caption(
            "Model: DecisionTreeClassifier (max_depth=4) trained on the historical Seaborn Titanic dataset "
            "(features: pclass, sex, age, fare). Educational example only, not real-world advice."
        )
    except FileNotFoundError:
        st.error(
            "The model file (`model.joblib`) is missing. Please run `train_model.py` "
            "(or `Train_Model_Colab.ipynb`) and place `model.joblib` in the app folder."
        )
    except ValueError as err:
        st.error(f"Invalid input: {err}")
    except Exception as err:
        st.error(f"Could not generate prediction: {err}")
