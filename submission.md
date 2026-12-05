Submission Header: 2. Illiquid Asset Valuation & Uncertainty Calibration
&amp;\
Candidate Name: Swetha J \
Institution & Roll Identifier: VIT Chennai | 23BCE1651 \
GitHub Repository Link: \
Target Commit Hash: \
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
   
