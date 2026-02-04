import streamlit as st
import numpy as np
from sklearn.linear_model import LogisticRegression
from transformers import pipeline
import json


# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="XYZ Bank GenAI Loan Assistant", layout="centered")

# ---------------- LOAD FREE GENAI MODEL ----------------
@st.cache_resource
@st.cache_data
def load_faq():
    with open("faq.json", "r") as f:
        return json.load(f)

FAQ_DATA = load_faq()

def load_chatbot():
    return pipeline("text-generation", model="distilgpt2")

chatbot = load_chatbot()

# def generate_reply(prompt):
#     response = chatbot(
#         f"You are a professional bank loan assistant. Reply politely: {prompt}",
#         max_length=120,
#         do_sample=True
#     )
#     return response[0]["generated_text"]

PREDEFINED_QA = {
    "education loan for ms in the usa": (
        "Yes, we offer education loans for MS programs in the USA. "
        "These loans can cover tuition fees, living expenses, and related academic costs."
    ),

    "eligible universities": (
        "Education loans are available for most recognized and accredited universities "
        "in the USA. Eligibility may vary based on university ranking and course type."
    ),

    "loan amount": (
        "The eligible loan amount depends on course cost, university, collateral, "
        "and co-applicant profile. Final eligibility is confirmed after assessment."
    ),

    "documents required": (
        "Common documents include admission letter, academic records, identity proof, "
        "income proof of co-applicant, and collateral documents if applicable."
    ),

    "repayment start": (
        "Repayment usually begins after course completion, along with a moratorium period, "
        "as per bank policy."
    )
}



# def generate_reply(prompt):
#     prompt_lower = prompt.lower()

#     # STEP 1: Check for safe banking responses
#     for key, safe_reply in SAFE_BANKING_RESPONSES.items():
#         if key in prompt_lower:
#             return safe_reply

#     # STEP 2: Policy-aligned GenAI response
#     policy_prompt = (
#         "You are a professional bank loan assistant.\n"
#         "Follow banking policies strictly.\n"
#         "Do NOT make guarantees.\n"
#         "Do NOT provide legal or financial advice.\n"
#         "Keep responses short, polite, and informative.\n\n"
#         f"Customer Question: {prompt}\n"
#         "Assistant Response:"
#     )

#     response = chatbot(
#         policy_prompt,
#         max_length=140,
#         do_sample=True,
#         temperature=0.6,
#         repetition_penalty=1.3,
#         top_k=40,
#         top_p=0.9
#     )

#     generated_text = response[0]["generated_text"]
#     reply = generated_text.replace(policy_prompt, "").strip()

#     return reply
def generate_reply(prompt):
    prompt_lower = prompt.lower()

    # STEP 1: Check predefined FAQ answers
    for key, answer in FAQ_DATA.items():
        if key in prompt_lower:
            return answer

    # STEP 2: Fallback safe response (no GenAI drift)
    return (
        "Thank you for your query. For detailed and personalized guidance, "
        "please proceed with the loan eligibility section or consult a bank representative."
    )




# ---------------- TRAIN ELIGIBILITY MODEL ----------------
X = np.array([
    [750, 800000, 2000000, 1],
    [720, 700000, 1500000, 1],
    [650, 400000, 2500000, 0],
    [680, 450000, 3500000, 0],
    [780, 900000, 1000000, 1],
    [620, 300000, 2000000, 0],
])

y = np.array([1, 1, 0, 0, 1, 0])

model = LogisticRegression()
model.fit(X, y)

# ---------------- CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #f4f6f8;
    font-family: 'Segoe UI', sans-serif;
}
.block-container {
    max-width: 700px;
}
.bank-card {
    background:#e77e19;
    padding: 40px;
    border-radius: 16px;
    box-shadow: 0px 6px 22px rgba(0,0,0,0.08);
    margin: auto;
}
.bank-header {
    color: #F58220;
    font-size: 28px;
    font-weight: 700;
    text-align: center;
}
.success-box {
    background-color: #eaf7ee;
    padding: 20px;
    border-left: 6px solid #28a745;
    border-radius: 6px;
}
.reject-box {
    background-color: #fdecea;
    padding: 20px;
    border-left: 6px solid #dc3545;
    border-radius: 6px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "messages" not in st.session_state:
    st.session_state.messages = []

# =================================================
# LOGIN PAGE
# =================================================
if not st.session_state.logged_in:

    st.markdown('<div class="bank-card">', unsafe_allow_html=True)
    st.markdown('<div class="bank-header">🏦 XYZ Bank</div>', unsafe_allow_html=True)

    user = st.text_input("Account ID")
    pwd = st.text_input("Password", type="password")

    if st.button("Login"):
        if user == "customer01" and pwd == "password123":
            st.session_state.logged_in = True
            st.success("Login Successful")
            st.rerun()
        else:
            st.error("Invalid Credentials")

    st.markdown('</div>', unsafe_allow_html=True)

# =================================================
# MAIN APP
# =================================================
else:

    feature = st.sidebar.selectbox(
        "Choose Feature",
        ["Loan Eligibility", "EMI Calculator", "Loan Chatbot"]
    )

    # -------------------------------------------
    # LOAN ELIGIBILITY
    # -------------------------------------------
    if feature == "Loan Eligibility":

        st.markdown('<div class="bank-card">', unsafe_allow_html=True)
        st.markdown('<div class="bank-header">🎓 Education Loan Eligibility</div>', unsafe_allow_html=True)

        credit_score = st.number_input("Credit Score", 300, 900)
        income = st.number_input("Annual Income (₹)", 0)
        loan_amount = st.number_input("Loan Amount Required (₹)", 0)
        collateral = st.selectbox("Collateral Available", ["Yes", "No"])

        collateral_val = 1 if collateral == "Yes" else 0

        if st.button("Check Eligibility"):

            user_data = np.array([[credit_score, income, loan_amount, collateral_val]])
            prediction = model.predict(user_data)[0]

            if prediction == 1:
                st.markdown('<div class="success-box">', unsafe_allow_html=True)
                st.write("### ✅ You Are Pre-Eligible")
                st.write("You may proceed with full loan application.")
                st.markdown('</div>', unsafe_allow_html=True)

            else:
                st.markdown('<div class="reject-box">', unsafe_allow_html=True)
                st.write("### ❌ Not Eligible")

                if credit_score < 700:
                    st.write("• Improve credit score")

                if income < 500000:
                    st.write("• Increase income eligibility")

                if collateral_val == 0:
                    st.write("• Providing collateral improves approval")

                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # -------------------------------------------
    # EMI CALCULATOR
    # -------------------------------------------
    elif feature == "EMI Calculator":

        st.markdown('<div class="bank-card">', unsafe_allow_html=True)
        st.markdown('<div class="bank-header">📊 EMI Calculator</div>', unsafe_allow_html=True)

        loan = st.number_input("Loan Amount", 0)
        rate = st.number_input("Interest Rate (%)", 0.0)
        tenure = st.number_input("Tenure (Years)", 0)

        if st.button("Calculate EMI"):

            r = rate / (12 * 100)
            n = tenure * 12

            if r > 0 and n > 0:
                emi = loan * r * (1+r)**n / ((1+r)**n - 1)
                st.success(f"Monthly EMI = ₹{int(emi)}")

        st.markdown('</div>', unsafe_allow_html=True)

    # -------------------------------------------
    # GENAI CHATBOT
    # -------------------------------------------
    elif feature == "Loan Chatbot":

        st.markdown('<div class="bank-card">', unsafe_allow_html=True)
        st.markdown('<div class="bank-header">🤖 GenAI Loan Assistant</div>', unsafe_allow_html=True)

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        user_input = st.chat_input("Ask about loans...")

        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})

            with st.chat_message("assistant"):
                reply = generate_reply(user_input)
                st.write(reply)

            st.session_state.messages.append({"role": "assistant", "content": reply})

        st.markdown('</div>', unsafe_allow_html=True)

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()
