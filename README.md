# Airline OTP Disruption & Risk Simulator

This project predicts when major Indian domestic airlines (IndiGo, Air India, SpiceJet, and Akasa Air) are headed for a high-delay day—and turns those predictions into an interactive Streamlit dashboard so anyone can test scenarios, simulate recovery timelines, and weigh operational trade-offs.


**1. What Problem Does This Solve?**

Airline delays rarely happen as isolated one-day hiccups. A bad weather spell or operational bottleneck often cascades across aircraft rotations for days at a time.

In this project, we define a "bad day" as any day an airline's On-Time Performance (OTP) drops into its own worst 20% from the training period, and we build a complete pipeline to:
1. Forecast next-day disruption risk using historical operations and weather seasons.
2. Calibrate risk percentages so a "70% alert" genuinely means a 7-in-10 chance of trouble.
3. Provide a range for tomorrow's exact OTP rather than a single rigid guess.
4. Stress-test every claim against multi-day delay streaks and shifting quarterly trends.



** 2. Key Takeaways from the Data**

- Recent momentum matters more than the calendar: Yesterday's OTP (prev_otp) and the 7-day rolling average (roll7_prev) carry almost all of the predictive signal. Once the model knows how an airline performed over the past week, knowing the season, day of the week, or passenger load factor adds almost nothing new.
- Simple beats complex: A clean Logistic Regression model (0.914 ROC-AUC) beat Random Forest, a tuned Neural Network, and a simple "bad yesterday" rule—proving that the underlying signal is largely linear.
- Calibration turns overly sensitive alerts into honest probabilities: Balancing class weights during training makes models overly cautious at a default 0.50 cutoff. Applying Platt scaling recalibrates those scores—cutting probability error (Brier score) from 0.133 down to 0.093 (nearly twice as accurate as the 0.177 baseline).
- Weather hits each airline differently: Permutation tests (2,000 circular calendar shifts) confirm true winter-fog disruption spikes for Akasa Air (~16x summer odds), IndiGo (~9x), and Air India (~7x). SpiceJet, by contrast, showed no repeating seasonal pattern—its bad days came from isolated operational slumps.



**3. Inside the Interactive Simulator**

The Streamlit web app lets you adjust live sliders in the sidebar (airline, date, yesterday's OTP, 7-day average, load factor, and alert threshold) across six interactive tabs:

1. What-If & Explain: See live calibrated risk scores for each model, inspect what drove the prediction, and view a Counterfactual Curve showing the exact OTP drop needed to trigger an alert.
2. 7-Day Cascade (Monte Carlo): Simulate 500 possible recovery paths after a sudden disruption shock and see how fast the airline bounces back.
3. Historical Replay: Pick any real date from the held-out test year to compare what our models predicted against what actually happened over the next 7 days.
4. Test Set, Calibration & Costs: Explore the full test-year timeline, confusion matrix, and an interactive Cost Curve that finds the best alert cutoff based on how costly a false alarm is compared to a missed disruption.
5. Airlines & Seasons: Compare all four airlines side by side across every season under identical operating conditions.
6. Robustness: Inspect the circular-shift and 14-day block-shuffle permutation charts proving our results beat random chance.

---

**4. Model Scoreboard**

Evaluated on the held-out test set (~23% bad-day rate):

| Model / Baseline | ROC-AUC | PR-AUC | F1 Score | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| Logistic Regression (+7-day avg) | 0.914 | 0.79 | 0.710 | Best ranking, calibration (0.093 Brier), and stability (F1 after calibration and 0.30 cutoff) |
| Neural Network (MLP, 5-seed avg) | 0.907 | — | 0.659 | Extra layers find no nonlinear gain over LogReg |
| Random Forest (400 trees) | 0.898 | 0.61 | 0.683 | Higher false-alarm rate and wider quarterly swings |
| Logistic Regression (no 7-day avg) | 0.889 | — | 0.653 | Shows the +0.025 AUC boost from 7-day context |
| Persistence Rule ("bad yesterday") | 0.877 | 0.73 | 0.706 | Strong naive rule of thumb before threshold tuning |
| Always Good Day (Baseline) | 0.500 | 0.23 | 0.000 | Baseline probability error (0.177 Brier score) |

Additional Checks:
- Forecast Intervals: Our calibrated quantile model captures actual next-day OTP 85.2% of the time inside its 80% band and 93.9% of the time inside its 90% band.
- Walk-Forward Testing: Across 9 expanding quarterly windows (starting July 2024), Logistic Regression leads on average (0.840 mean ROC-AUC), while highlighting concept drift as bad-day rates shift from 61.7% (2024-Q3) to 3.3% (2025-Q3).
- Spell-Preserving Shuffles: Logistic Regression (0.914 AUC) beat all 300 14-day block-shuffled runs (highest fluke: 0.873, p = 0.003).

---

## Quick Start

### 1. Set up your environment
```bash
python -m venv .venv

# Activate on Windows PowerShell:
.venv\Scripts\Activate.ps1

# Activate on macOS / Linux:
# source .venv/bin/activate

pip install numpy pandas scikit-learn scipy matplotlib joblib streamlit
