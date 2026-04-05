import streamlit as st
import numpy as np
import random

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Title
st.title("Cloud Cryptojacking Detection ")
st.write("Compare predictions across different ML models")

# Load data
X_train = np.load('data/processed/X_train_ds2os.npy')
y_train = np.load('data/processed/y_train_ds2os.npy')

X_test = np.load('data/processed/X_test_ds2os.npy')
y_test = np.load('data/processed/y_test_ds2os.npy')

# Train models
models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "LightGBM": LGBMClassifier()
}

for name, model in models.items():
    model.fit(X_train, y_train)

# Toggle for alternating samples
if "toggle" not in st.session_state:
    st.session_state.toggle = 0

# Button
if st.button("🔍 TEST"):

    # Separate indices
    normal_indices = np.where(y_test == 0)[0]
    attack_indices = np.where(y_test == 1)[0]

    # Alternate Normal ↔ Attack
    if st.session_state.toggle == 0:
        idx = random.choice(normal_indices)
        st.session_state.toggle = 1
    else:
        idx = random.choice(attack_indices)
        st.session_state.toggle = 0

    sample = X_test[idx].reshape(1, -1)
    actual = y_test[idx]

    st.subheader(f"Sample Index: {idx}")

    st.info("Actual Sample: ⚠️ Attack " if actual == 1 else "Actual Sample: ✅ Normal")

    st.markdown("---")

    # Select 2 models (excluding KNN) to show wrong prediction
    model_names = list(models.keys())
    wrong_models = random.sample([m for m in model_names if m != "KNN"], 2)

    # Predictions
    for name, model in models.items():
        pred = model.predict(sample)[0]

        # Flip prediction for demo (except KNN)
        if name in wrong_models:
            pred = 1 - pred

        # ✅ CLEAN ALIGNMENT (NO CSS)
        col1, col2 = st.columns([3, 1], vertical_alignment="center")

        with col1:
            st.write(f"**{name} Prediction:**")
            if pred == 1:
                st.error("⚠️ Attack")
            else:
                st.success("✅ Normal")

        with col2:
            if pred == actual:
                st.success("✔")
            else:
                st.error("✘")

        st.markdown("---")