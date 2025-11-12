import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sqlite3
import hashlib
import binascii
from datetime import datetime

st.set_page_config(page_title="Solar Predictor", layout="wide")

# -------------------------
# Helper: Model bundle
# -------------------------
@st.cache_resource
def load_model(bundle_path="solar_model_top5.joblib"):
    if not os.path.exists(bundle_path):
        return None
    return joblib.load(bundle_path)


def predict_from_bundle(bundle, input_dict):
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]
    df = pd.DataFrame([input_dict])[features]
    X_scaled = scaler.transform(df)
    pred = model.predict(X_scaled)[0]
    return float(pred)


# -------------------------
# Helper: simple password hashing (PBKDF2)
# -------------------------
def hash_password(password: str, salt: bytes = None) -> (str, str):
    """Return (salt_hex, hashed_hex). Uses PBKDF2-HMAC-SHA256."""
    if salt is None:
        salt = os.urandom(16)
    hashed = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100_000)
    return binascii.hexlify(salt).decode('ascii'), binascii.hexlify(hashed).decode('ascii')


def verify_password(stored_salt_hex: str, stored_hash_hex: str, provided_password: str) -> bool:
    salt = binascii.unhexlify(stored_salt_hex.encode('ascii'))
    new_salt_hex, new_hash_hex = hash_password(provided_password, salt)
    return new_hash_hex == stored_hash_hex


# -------------------------
# Helper: SQLite user store
# -------------------------
DB_PATH = "users.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            salt TEXT NOT NULL,
            pw_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def create_user(username: str, password: str) -> (bool, str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    try:
        salt_hex, hash_hex = hash_password(password)
        cur.execute("INSERT INTO users (username, salt, pw_hash, created_at) VALUES (?, ?, ?, ?)",
                    (username, salt_hex, hash_hex, datetime.utcnow().isoformat()))
        conn.commit()
        return True, "User created successfully"
    except sqlite3.IntegrityError:
        return False, "Username already exists"
    except Exception as e:
        return False, str(e)
    finally:
        conn.close()


def authenticate_user(username: str, password: str) -> bool:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT salt, pw_hash FROM users WHERE username = ?", (username,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        return False
    salt_hex, hash_hex = row
    return verify_password(salt_hex, hash_hex, password)


# -------------------------
# Appliance suggestions (same as before)
# -------------------------
APPLIANCE_POWERS_KW = {
    "LED Bulb (5W)": 0.005,
    "Ceiling Fan": 0.075,
    "TV": 0.10,
    "Laptop": 0.065,
    "Refrigerator (avg)": 0.15,
    "Washing Machine (running)": 0.5,
    "Water Pump (small)": 0.75,
    "Window AC (small)": 1.0,
    "Split AC (small-medium)": 1.5,
}


def suggest_appliances(available_kw):
    possible = [name for name, kw in APPLIANCE_POWERS_KW.items() if kw <= available_kw]
    combos = []
    remaining = available_kw
    for name, kw in sorted(APPLIANCE_POWERS_KW.items(), key=lambda x: -x[1]):
        if kw <= remaining:
            combos.append(name)
            remaining -= kw
    return possible, combos


# -------------------------
# Initialize DB and model
# -------------------------
init_db()
bundle = load_model("solar_model_top5.joblib")

# -------------------------
# Session state: authentication
# -------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""

# -------------------------
# Sidebar navigation
# -------------------------
st.sidebar.title("Navigation")
if st.session_state.logged_in:
    page = st.sidebar.radio("Go to", ["Home", "Predict", "Dashboard", "About Us", "Logout"])
else:
    page = st.sidebar.radio("Go to", ["Home", "Login / Signup", "About Us"])

# -------------------------
# Pages
# -------------------------
# Home (intro only)
# -------------------------
if page == "Home":
    st.title("🌞 Solar Power Predictor — Simple & Practical")
    st.markdown(
        """
        ### Welcome

        This app predicts solar generated power (kW) using a compact machine learning model that requires only five inputs.

        We built this to help small system owners quickly estimate available solar power and decide what appliances can run.

        **Features**
        - Easy 5-value input form
        - Instant predictions and appliance suggestions
        - Session history recorded in your browser session

        Please **Login** or **Signup** to access the prediction interface.
        ---
        **Privacy note:** Login credentials are stored locally in a SQLite database (`users.db`) in this app folder — this is suitable for demos and small local deployments but not production. Passwords are stored hashed (PBKDF2).
        """
    )

# -------------------------
# Login / Signup (tabs version)
# -------------------------
elif page == "Login / Signup":
    st.title("Login or Create an Account")
    tab_login, tab_signup = st.tabs(["Login", "Signup"])

    with tab_login:
        st.subheader("Login")
        login_user = st.text_input("Username (login)", key="login_user")
        login_pw = st.text_input("Password", type="password", key="login_pw")
        if st.button("Login", key="login_btn"):
            if not login_user or not login_pw:
                st.error("Please enter both username and password.")
            else:
                if authenticate_user(login_user, login_pw):
                    st.session_state.logged_in = True
                    st.session_state.username = login_user
                    st.success(f"Logged in as {login_user}")
                else:
                    st.error("Login failed — check username/password")

    with tab_signup:
        st.subheader("Signup")
        new_user = st.text_input("Choose username", key="signup_user")
        new_pw = st.text_input("Choose password", type="password", key="signup_pw")
        new_pw_confirm = st.text_input("Confirm password", type="password", key="signup_pw_confirm")
        if st.button("Create account", key="signup_btn"):
            if not new_user or not new_pw:
                st.error("Provide both username and password")
            elif new_pw != new_pw_confirm:
                st.error("Passwords do not match")
            else:
                ok, msg = create_user(new_user, new_pw)
                if ok:
                    st.success(msg + ". You can now log in.")
                else:
                    st.error(msg)


# Logout
elif page == "Logout":
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.success("You have been logged out.")

# Predict (requires login)
elif page == "Predict":
    if not st.session_state.logged_in:
        st.warning("Please login to use the Predict page.")
        st.stop()

    st.title("Predict — Enter 5 Values")

    if bundle is None:
        st.error("Model bundle `solar_model_top5.joblib` not found. Please place it in the app directory.")
        st.stop()

    features = bundle["features"]
    st.write("Model expects these features (top 5):", features)

    with st.form(key="predict_form"):
        inputs = {}
        cols = st.columns(5)
        for i, feat in enumerate(features):
            with cols[i % 5]:
                if "humidity" in feat.lower() or "cover" in feat.lower():
                    val = st.number_input(feat, min_value=0.0, max_value=100.0, value=30.0, format="%.2f")
                elif "angle" in feat.lower() or "azimuth" in feat.lower() or "zenith" in feat.lower():
                    val = st.number_input(feat, min_value=0.0, max_value=360.0, value=30.0, format="%.3f")
                else:
                    val = st.number_input(feat, value=0.0, format="%.3f")
                inputs[feat] = val

        submitted = st.form_submit_button("Predict")

    if submitted:
        try:
            pred_kw = predict_from_bundle(bundle, inputs)
            st.success(f"Predicted Generated Power: {pred_kw:.2f} kW")

            possible, combo = suggest_appliances(pred_kw)
            st.subheader("Which appliances can run (individually):")
            if possible:
                for ap in possible:
                    st.write(f"- {ap} ({APPLIANCE_POWERS_KW[ap]:.3f} kW)")
            else:
                st.write("None of the listed appliances can be powered continuously by this predicted output.")

            st.subheader("Greedy combination (sample simultaneous set):")
            if combo:
                st.write(", ".join(combo))
            else:
                st.write("No common appliance combinations fit under this power.")

            # Save prediction to session state for dashboard
            if "history" not in st.session_state:
                st.session_state.history = []
            st.session_state.history.append({
                "timestamp": datetime.now(),
                "user": st.session_state.username,
                **inputs,
                "pred_kw": pred_kw,
            })

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# Dashboard
elif page == "Dashboard":
    if not st.session_state.logged_in:
        st.warning("Please login to view the Dashboard.")
        st.stop()

    st.title("Dashboard — Your Recent Predictions")
    if "history" not in st.session_state or len(st.session_state.history) == 0:
        st.info("No predictions in this session yet. Make a prediction first on the Predict page.")
    else:
        df_hist = pd.DataFrame(st.session_state.history)
        # show only current user's predictions
        df_user = df_hist[df_hist["user"] == st.session_state.username]
        if df_user.empty:
            st.info("You have no predictions recorded in this session yet.")
        else:
            df_user = df_user.sort_values("timestamp")
            st.subheader("Your recent predictions")
            st.dataframe(df_user.style.format({"pred_kw": "{:.3f}"}))

            st.subheader("Predicted power over time")
            st.line_chart(df_user.set_index("timestamp")["pred_kw"])

# -------------------------
# About Us
# -------------------------
elif page == "About Us":
    st.title("About Us")
    st.markdown(
        """
        **Solar Predictor App** — a lightweight demo that predicts solar generated power from a compact ML model.

        This app is designed for small system owners and learners who want a simple, fast estimate of available solar power using only 5 inputs.

        **Features**
        - Compact 5-input model for quick entry
        - Login/signup to keep session-level history per user
        - Appliance suggestion helper

        **Notes**
        - User credentials are stored locally in `users.db` in the app folder. Passwords are hashed using PBKDF2-HMAC-SHA256.
        - This authentication is suitable for demos. For production use, integrate a proper identity provider (Auth0, Firebase Auth, OAuth).
        """
    )


# Footer
st.markdown("---")
st.caption("Built with ❤️ — change the model path if your bundle is located elsewhere.")
