# Problem

In a SIM swap, a criminal gets a victim's phone number moved to a new SIM, receives the victim's OTPs and takes over their accounts. People also replace SIMs for ordinary reasons, so a swap is a risk signal, not proof.

**Objective:** when a customer accesses an account after a SIM replacement, score the fraud risk, explain it, and recommend allow, extra verification, or hold and review.

**Requirements**
- Return a score, band, action and reasons for one event, and reject bad input.
- Never block permanently. The strongest action is a hold with human review and a recovery route.
- Extra verification must not use SMS to the affected number.

**Hypotheses:** H1 to H5 are tested in `reports/hypotheses.md` and H6 in `reports/experiments.md`.

**Limits**
- The Kaggle data is synthetic and Indian (UPI payments). Results do not carry over to real fraud or to other countries.
- One row is one customer snapshot with no dates, so changes over time cannot be tested.
- 66% of rows show a SIM replacement within a year but a 12-month count of 0. It is reported, not "fixed".
- The dataset page does not say how the label was made.
