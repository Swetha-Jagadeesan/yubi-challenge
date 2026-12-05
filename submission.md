Submission Header: 2. Illiquid Asset Valuation & Uncertainty Calibration\
Candidate Name: Swetha J \
Institution & Roll Identifier: VIT Chennai | 23BCE1651 \
GitHub Repository Link: https://github.com/Swetha-Jagadeesan/yubi-challenge.git  \
Target Commit Hash: dfbd5189f76bc2e53b102c005c419422e6f26b20
1. Problem Definition \
   Illiquid corporate bonds are less traded. They can experience staleness in their last known traded price, which does not reflect their value estimate in the subsequent valuation period.\
BondIQ uses the last trades, bond features, and movements in the yield curve to estimate the prices of the bonds. It also offers prediction intervals.
2. Solution Approach with usecase\
   User Workflow\
   Enter the time to maturity on the bond, enter YTM if required, and choose the valuation date.\
   View similar bonds from history.\
   Select a similar bond.\
   Enter the face value.\
   View the bond price and the monetary value forecast.\
   Look at 90%, 95% prediction intervals, age, and trading frequency.\
   Decision Trade-offs\
   Market adjusted benchmark: Considers duration and convexity along with historical prices.\
   XGBoost: Understands non-linear adjustments to residuals.\
   Chronological split: Provides a more realistic future forecast.\
   Pre-trained model: Does not have to be trained again upon running the application.\
   Streamlit: User interface which does not require any programming knowledge.\
3. User Interface Design wherever applicable
   BondIQ makes use of Streamlit and offers:\
   Search by Bond maturity and YTM.\
   Date and Face Value.\
   Predicted Clean Price and Money Amount.\
   90% and 95% Prediction Intervals.\
   Staleness of the transactions and activity.\
   Recent transactions. CSV Export.\
4. System Architecture & Technical Approach\
   Historical Data → Feature Engineering → Market-Adjusted Baseline → XGBoost Residual Model → Prediction Intervals → Streamlit Dashboard.
   Dataset: OSBAP Daily Corporate Bond Panel (2017–2025).\
   Source: https://openbondassetpricing.com/data/
   Technology Stack:\
   Python, pytest, streamlit, DuckDB, PyArrow\
5. Invariants, Concurrency & Edge Conditions\
   System Invariants\
Future valuation dates are disallowed.\
Live inferences require only transactions before the valuation date.\
Missing transaction entries do not equal zero pricing.\
Invalid and non-finite model results are disallowed.\
Face-value scaling conforms to the clean price convention.\
Historical data excludes any transactions at or after the valuation date.\
Edge Condition Tests Covered\
Invalid maturity and numerical input.\
Invalid/missing/infinite results.\
Future valuation dates.\
Transactions on same day.\
Invalid duration.\
The current application has 27 reported passing pytest tests.\
6. Empirical Benchmarks & Performance Metrics\
   MAE => Baseline: 0.5312 XGBoost : 0.5094\
   RMSE=> Baseline: 1.1110 XGBoost: 1.0416\
7. Trade-Off Analysis & Scalability Limits\
   Trade-offs\
Both DuckDB and Parquet minimize unnecessary load of big data sets.\
Financial baselines increase interpretability.\
XGBoost models non-linear residuals.\
Prediction intervals are easier to infer but might not represent sub-group uncertainties.\
Pre-inference lowers start-up computations.\
\
Scalability Limitations\
For 10x data volume, the probable limitations could be:
Historical data search.\
Computational costs during features extraction.\
Batch prediction for bigger data volumes.\
Multiple database queries.\
Improvements Proposed\
Partition historical data based on date.
Incremental features extraction.
Cache frequently used bond history.
8. AI Assistance Audit Log
   Tools Used to Build the AI\
ChatGPT was used in code testing, test building, model explanation, and documentation.\
AI-assisted Mistake Example\
The first launch attempt made an assumption that app.py existed in src/. This file was located at the project root, resulting in a file-not-found error.\
The problem was fixed through inspection of the project structure and modification of the application path.\
   
