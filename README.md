# Titanic Survival Predictor - Streamlit Web App (Project 5)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ranisconsoligodwin-prog/titanic-streamlit-app-project-05/blob/main/Train_Model_Colab.ipynb)

Interactive Streamlit ML web app deploying a Scikit-Learn `DecisionTreeClassifier` (`max_depth=4`) trained on the Titanic dataset (`pclass`, `sex`, `age`, `fare`).

## Files
- `app.py` — Streamlit web app with `@st.cache_resource` model loading, input validation, sliders/selectors, `predict_proba` metric output, and error handling.
- `train_model.py` — Script to train and export `model.joblib`.
- `Train_Model_Colab.ipynb` — Colab notebook to train and download `model.joblib` without local setup.
- `requirements.txt` — Python dependencies for Streamlit Community Cloud.

## Deploy on Streamlit Community Cloud
1. Open [Train_Model_Colab.ipynb](https://colab.research.google.com/github/ranisconsoligodwin-prog/titanic-streamlit-app-project-05/blob/main/Train_Model_Colab.ipynb) in Google Colab, run both cells to download `model.joblib`, and upload `model.joblib` to this GitHub repository (**Add file -> Upload files**).
2. Go to [share.streamlit.io](https://share.streamlit.io/), sign in with GitHub, and deploy `ranisconsoligodwin-prog/titanic-streamlit-app-project-05` with main file `app.py`.
3. Test the live URL (including on your phone) and take a prediction screenshot for submission.
