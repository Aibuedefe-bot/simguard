"""Run: python -m streamlit run dashboard/app.py"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so we can import from src/

from src.models.predict import assess, assess_many, load_bundle  # noqa: E402

# Plain words for the reasons the model returns.
REASON_TEXT = {
    "RECENT_SIM_REPLACEMENT": "The SIM was replaced recently",
    "FREQUENT_SIM_REPLACEMENTS": "The SIM was replaced several times this year",
    "IMEI_CHANGED": "The number moved to a different phone",
    "DEVICE_CHANGES": "The device changed recently",
    "NEW_DEVICE_LOGIN": "Someone logged in from a new device",
    "MANY_OTPS_SENT": "Many one-time codes were sent",
    "FAILED_OTPS": "Wrong one-time codes were entered",
    "FAST_OTP_REQUESTS": "One-time codes were requested quickly",
    "FAST_TRANSACTIONS": "Many payments in a short time",
    "HIGH_TRANSACTION_AMOUNT": "A lot of money was sent",
    "BENEFICIARY_JUST_ADDED": "A new payee was just added",
    "NEW_BENEFICIARIES": "Several new payees",
    "LARGE_TRANSACTION": "An unusually large payment",
}
ORDINARY = {
    "Hours_Since_SIM_Replacement": 1850, "SIM_Replacement_Count_12M": 0, "Device_IMEI_Change": 0,
    "Device_Change_Count_30D": 0, "New_Device_Login": 0, "SMS_OTP_Count": 5, "Failed_OTP_Attempts": 1,
    "OTP_Request_Velocity": 3, "UPI_Transaction_Velocity": 6, "UPI_Amount_Last_24H": 5000,
    "Beneficiary_Added_Last_24H": 0, "New_Beneficiary_Count": 0, "Large_Transaction_Flag": 0,
    "Account_Age_Days": 2500, "KYC_Updated_Recently": 0, "Roaming_Flag": 0, "Recharge_Frequency_30D": 3,
    "Last_Recharge_Value": 500, "Average_Recharge_Value_90D": 500,
}
STORIES = {
    "An ordinary customer": ORDINARY,
    "Lost phone, SIM replaced yesterday": ORDINARY | {"Hours_Since_SIM_Replacement": 20, "SIM_Replacement_Count_12M": 1},
    "A likely account takeover": ORDINARY | {
        "Hours_Since_SIM_Replacement": 20, "SIM_Replacement_Count_12M": 2, "Device_IMEI_Change": 1, "New_Device_Login": 1,
        "SMS_OTP_Count": 18, "Failed_OTP_Attempts": 5, "OTP_Request_Velocity": 10, "UPI_Transaction_Velocity": 15,
        "UPI_Amount_Last_24H": 32000, "Beneficiary_Added_Last_24H": 2, "New_Beneficiary_Count": 2, "Large_Transaction_Flag": 1},
}


def overview():
    data = json.loads((ROOT / "reports/dashboard.json").read_text(encoding="utf-8"))
    st.title("SIMGuard")
    with st.container(border=True):
        st.subheader("Our aim")
        st.write("In a SIM swap, a criminal moves your phone number to their own SIM, receives your one-time codes and gets into "
                 "your accounts. **SIMGuard aims to spot this before money is lost, without punishing people who simply replaced a lost phone.**")

    objectives = [
        (":red[:material/search:] **Spot it**", "Score how risky an account access looks."),
        (":orange[:material/chat:] **Explain it**", "Give the reasons in plain words."),
        (":violet[:material/balance:] **Act fairly**", "Allow, check again, or ask a person. Never block for good."),
        (":green[:material/verified:] **Be honest**", "Show the mistakes and the limits."),
    ]
    for column, (title, text) in zip(st.columns(4), objectives):
        with column.container(border=True, height="stretch"):
            st.markdown(title)
            st.caption(text)

    st.subheader("Results")
    st.caption("Saved from the final test on 100,000 customers the model had never seen. To use the model yourself, open a Check page.")
    choice = st.segmented_control("What the model can see", ["All signals", "SIM and device only"], default="All signals", required=True)
    model = data["models"]["full" if choice == "All signals" else "limited"]
    m = model["metrics"]
    cards = st.columns(4)
    cards[0].metric("Fraud caught", f"{m['tp']:,} of {data['fraud']:,}", border=True)
    cards[1].metric("False alarms", f"{m['fp']:,} of {m['fp'] + m['tn']:,}", border=True)
    cards[2].metric("Sent to a person", f"{model['held']:,}", border=True)
    cards[3].metric("Asked for one more check", f"{model['extra_check']:,}", border=True)
    if choice == "All signals":
        st.info("**Why so good?** The data is computer-made and its fraud is easy to spot. Real fraud is much harder. "
                "Try *SIM and device only* for a tougher test.")
    else:
        st.info("**A tougher test.** With less information the model still catches most fraud, but raises more false alarms.")

    left, right = st.columns([3, 2])
    with left.container(border=True, height="stretch"):
        st.markdown("**Can the model tell them apart?**")
        st.caption("Two separate hills mean yes. Where they overlap, it can make mistakes.")
        st.altair_chart(hills(model["distribution"]))
    with right.container(border=True, height="stretch"):
        st.markdown("**Warning signs**")
        st.caption("How often each one appears in fraud")
        for sign in data["warning_signs"]:
            genuine = "under 1%" if sign["genuine"] < 0.01 else f"{sign['genuine']:.0%}"
            st.progress(sign["fraud"], f"{sign['sign']}: **{sign['fraud']:.0%}** (genuine customers: {genuine})")


def hills(distribution):
    """Share of genuine and fraud customers at each risk score."""
    table = pd.DataFrame({"score": distribution["middle"], "Genuine": distribution["genuine"], "Fraud": distribution["fraud"]})
    return alt.Chart(table.melt("score", var_name="group", value_name="share")).mark_area(opacity=0.5, line=True).encode(
        x=alt.X("score", title="Safer   ←   risk score   →   Riskier", axis=alt.Axis(labels=False, ticks=False, grid=False)),
        y=alt.Y("share", stack=None, title="Share of each group", axis=alt.Axis(format="%", tickCount=4)),
        color=alt.Color("group", title=None, legend=alt.Legend(orient="top", symbolOpacity=1),
                        scale=alt.Scale(domain=["Genuine", "Fraud"], range=["#0891b2", "#f43f5e"])),
        tooltip=["group", alt.Tooltip("share", format=".1%")],
    ).properties(height=280, background="transparent")


def check_customer():
    st.title("Check a customer")
    st.caption(f":green[:material/bolt:] The trained model ({load_bundle()['version']}) scores this live, every time you change something.")
    event = dict(STORIES[st.selectbox("Pick a story, then change anything you like", list(STORIES))])
    left, right = st.columns(2, gap="large")

    with left:
        def number(label, column):
            event[column] = st.number_input(label, min_value=0, value=event[column])

        def tick(label, column):
            event[column] = int(st.checkbox(label, value=bool(event[column])))

        number("Hours since the SIM was replaced", "Hours_Since_SIM_Replacement")
        number("One-time codes sent", "SMS_OTP_Count")
        number("Wrong codes entered", "Failed_OTP_Attempts")
        number("Money sent in the last 24 hours", "UPI_Amount_Last_24H")
        number("Payees added in the last 24 hours", "Beneficiary_Added_Last_24H")
        tick("Login from a new device", "New_Device_Login")
        tick("The number is in a different phone", "Device_IMEI_Change")
        st.caption("The other details the model uses come from the story you picked.")

    result = assess(event, load_bundle())
    chance = result["fraud_probability"]
    with right:
        if result["risk_level"] == "HIGH":
            st.error("**HIGH risk**: pause and ask a person to review")
        elif result["risk_level"] == "MEDIUM":
            st.warning("**MEDIUM risk**: ask for one more check, not by SMS")
        else:
            st.success("**LOW risk**: let the customer continue")
        st.metric("Chance of fraud", "over 99.9%" if chance > 0.999 else "under 0.1%" if chance < 0.001 else f"{chance:.1%}")

        st.markdown("**Why?** A longer bar raised the risk more.")
        reasons = result["risk_indicators"]
        for reason in reasons:
            st.progress(reason["contribution"] / reasons[0]["contribution"], REASON_TEXT[reason["code"]])
        if not reasons:
            st.write("Nothing looks unusual.")
        st.caption("The model can be wrong. A SIM replacement is a warning sign, not proof.")


def check_file():
    st.title("Check a file")
    st.caption("The trained model scores every customer in the file. Do not upload real personal data.")
    upload = st.file_uploader("Upload a CSV with the same columns as the dataset", type="csv")
    if upload:
        customers = pd.read_csv(upload)
    elif st.toggle("No file? Use 1,000 customers the model has never seen"):
        customers = pd.read_csv(ROOT / "dashboard/sample_customers.csv")
    else:
        return

    try:
        result = assess_many(customers, load_bundle())
    except ValueError as problem:
        st.error(str(problem))
        return
    for column, level in zip(st.columns(3), ["LOW", "MEDIUM", "HIGH"]):
        column.metric(f"{level.capitalize()} risk", f"{(result['risk'] == level).sum():,}", border=True)

    table = pd.DataFrame({"Chance of fraud": result["chance"] * 100, "Risk": result["risk"]})
    if "Customer_ID" in customers:
        table.insert(0, "Customer", customers["Customer_ID"])
    if "Is_Fraud" in customers:
        table["Really fraud?"] = customers["Is_Fraud"].map({0: "No", 1: "Yes"})
    table = table.sort_values("Chance of fraud", ascending=False)
    st.markdown("**Riskiest first**")
    st.dataframe(table, hide_index=True, column_config={
        "Chance of fraud": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})
    st.download_button("Download the results", table.to_csv(index=False), "simguard_results.csv")


def how_it_works():
    bundle = load_bundle()
    st.title("How it works")
    st.markdown(f"""
1. **Learn.** The model studied 300,000 made-up customers. 1 in 100 was fraud.
2. **Look for clues.** It checks SIM changes, devices, one-time codes and payments.
3. **Score.** It turns the clues into a chance of fraud.
4. **Decide.** Above {bundle['medium_threshold']:.0%}, ask for one more check. Above {bundle['high_threshold']:.0%}, a person reviews it.
5. **Explain.** Every decision comes with its reasons.
""")
    st.subheader("What it cannot do")
    st.markdown("""
- **It has not seen real fraud.** The data is computer-made, so real results would be worse.
- **It does not follow customers over time.** The data has no dates.
- **It cannot prove fraud.** People replace lost phones every day, so a person makes the final call.
""")


st.set_page_config(page_title="SIMGuard", page_icon=":material/shield:", layout="wide")
if not (ROOT / "models/full.joblib").exists() or not (ROOT / "reports/dashboard.json").exists():
    st.error("No trained model yet. Run `python -m src.models.train`, then `python -m src.evaluation.final_test`.")
    st.stop()

pages = {"Overview": overview, "Check a customer": check_customer, "Check a file": check_file, "How it works": how_it_works}
page = st.sidebar.radio("SIMGuard", list(pages))
st.sidebar.warning("Demo on synthetic data")
pages[page]()
