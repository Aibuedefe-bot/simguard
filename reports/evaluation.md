# Evaluation summary

**The data is synthetic. These results show that the pipeline works, not that it catches real fraud.**

Full numbers: `test_results.md` (test set), `model_comparison.md`, `experiments.md` and `thresholds.md` (validation).

## Why the full model is almost perfect

It has PR-AUC 1.0000 and makes 1 mistake in 100,000 test rows. We treated that as a possible bug:

- Shuffling the labels drops PR-AUC to about 0.01, so the pipeline does not leak.
- Removing hours since replacement or the 12-month count changes nothing, so no single SIM column gives the label away.
- In the first audit, OTP columns alone scored about 0.99 and payment columns about 0.98.

The likely cause is that the generator drew fraud rows from very different ranges. That is a property of the data, not of the model.

## The limited model is more informative

With SIM and device columns only, test PR-AUC is 0.9752 (95% interval 0.9689 to 0.9812). It catches 994 of 1,000 frauds with 548 false alarms. If fraud were 0.1% instead of 1%, precision would fall from 64.5% to about 15%.

## Missed fraud, read by hand

On the 50,000 validation rows not used for calibration, the full model missed none. The limited model put 5 of 500 frauds in the low band:

- Four had a swap 254 to 320 hours ago (about 11 to 13 days), against a median of 60 hours for fraud.
- The fifth had a swap 141 hours ago and no other sign at all.
- None showed more than one device sign.

The limited model leans on how recent the swap is, so a patient attacker who waits two weeks could slip through. OTP and payment signals close that gap in this data.

## Limits

- The probability is calibrated on synthetic data at 1% fraud. It would need recalibrating anywhere else.
- Validation data was used for comparing models, calibration and checking thresholds. The first audit and the EDA also looked at the whole file, so the test set is not perfectly unseen.
- Model settings were not tuned.
