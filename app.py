import streamlit as st
import pandas as pd
import numpy as np
import duckdb
import joblib
from pathlib import Path
from datetime import date

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "bondiq_model.joblib"
SOURCE_PATH = BASE_DIR / "data" / "processed" / "bond_features.parquet"
MARKET_PATH = BASE_DIR / "data" / "processed" / "asof" / "market_data.parquet"

Q90 = 1.2432
Q95 = 1.9665

FEATURES = [
    "last_observed_price",
    "days_since_last_trade",
    "previous_ytm",
    "previous_maturity",
    "previous_duration",
    "previous_convexity",
    "previous_credit_spread",
    "previous_trade_count",
    "previous_qvolume",
    "previous_dvolume",
    "previous_bid",
    "previous_ask",
    "previous_bond_age",
    "previous_amount",
    "market_yield_at_valuation",
    "market_rate_change_since_trade",
]


# ============================================================
# LOAD MODEL AND MARKET DATA
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_market_data():
    if not MARKET_PATH.exists():
        raise FileNotFoundError(f"Market data not found: {MARKET_PATH}")

    return pd.read_parquet(MARKET_PATH)



def safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default

        result = float(value)

        if not np.isfinite(result):
            return default

        return result

    except (TypeError, ValueError, OverflowError):
        return default

# ============================================================
# MARKET YIELD
# ============================================================

def get_market_yield(market_data, valuation_date):
    valuation_date = pd.Timestamp(valuation_date)

    data = market_data.copy()
    data["date"] = pd.to_datetime(data["date"])

    eligible = data[data["date"] <= valuation_date]

    if eligible.empty:
        raise ValueError(
            "No market yield data available on or before valuation date."
        )

    latest = eligible.sort_values("date").iloc[-1]

    return safe_float(latest["market_yield"])

# ============================================================
# BOND HISTORY
# ============================================================

def get_bond_history(cusip, valuation_date):
    valuation_date = pd.Timestamp(valuation_date)

    con = duckdb.connect()

    try:
        same_day = con.execute(
            """
            SELECT COUNT(*)
            FROM read_parquet(?)
            WHERE cusip_id = ?
              AND CAST(trade_date AS DATE) = ?
            """,
            [
                str(SOURCE_PATH),
                cusip,
                valuation_date.date(),
            ],
        ).fetchone()[0]

        if same_day > 0:
            raise ValueError(
    "A transaction on the selected valuation date is not allowed."
)

        history = con.execute(
            """
            SELECT *
            FROM read_parquet(?)
            WHERE cusip_id = ?
              AND CAST(trade_date AS DATE) < ?
            ORDER BY trade_date DESC
            LIMIT 1
            """,
            [
                str(SOURCE_PATH),
                cusip,
                valuation_date.date(),
            ],
        ).df()

        if history.empty:
            raise ValueError(
                "No historical transaction exists before this valuation date."
            )

        return history.iloc[0].to_dict()

    finally:
        con.close()


# ============================================================
# RECENT TRANSACTION HISTORY
# ============================================================

# ============================================================
# RECENT TRANSACTION HISTORY
# ============================================================

def get_recent_transaction_history(cusip, valuation_date, limit=10):
    valuation_date = pd.Timestamp(valuation_date)

    con = duckdb.connect()

    try:
        history = con.execute(
            """
            SELECT *
            FROM read_parquet(?)
            WHERE cusip_id = ?
              AND CAST(trade_date AS DATE) < ?
            ORDER BY trade_date DESC
            LIMIT ?
            """,
            [
                str(SOURCE_PATH),
                cusip,
                valuation_date.date(),
                limit,
            ],
        ).df()

        if history.empty:
            return pd.DataFrame(
                columns=[
                    "trade_date",
                    "price",
                    "ytm",
                    "trade_count",
                    "qvolume",
                    "dvolume",
                ]
            )

        # Support both raw and engineered column names.
        column_options = {
            "trade_date": ["trade_date"],
            "price": ["pr", "target_price", "previous_price"],
            "ytm": ["ytm", "previous_ytm"],
            "trade_count": ["trade_count", "previous_trade_count"],
            "qvolume": ["qvolume", "previous_qvolume"],
            "dvolume": ["dvolume", "previous_dvolume"],
        }

        output = pd.DataFrame(index=history.index)

        for output_column, candidates in column_options.items():
            matching = next(
                (
                    column
                    for column in candidates
                    if column in history.columns
                ),
                None,
            )

            output[output_column] = (
                history[matching]
                if matching is not None
                else np.nan
            )

        return output.reset_index(drop=True)

    finally:
        con.close()

# ============================================================
# STALENESS ASSESSMENT
# ============================================================
def assess_staleness(days_since_last_trade):

    if days_since_last_trade <= 7:
        return "Recent transaction", "success"

    elif days_since_last_trade <= 30:
        return "Moderately stale", "warning"

    else:
        return "Highly stale", "error"

def search_bonds_by_details(
    maturity_years,
    ytm=None,
    valuation_date=None,
    maturity_tolerance=0.5,
    ytm_tolerance=0.01,
    limit=20,
):
    """
    Search for bonds using remaining maturity and optional YTM.

    Important:
    1. Uses only records strictly before valuation date.
    2. Selects the latest historical record for each CUSIP first.
    3. Filters the latest records by maturity and optional YTM.
    """

    maturity_years = safe_float(maturity_years, default=np.nan)

    if not np.isfinite(maturity_years) or maturity_years <= 0:
        raise ValueError("Enter a valid positive maturity value.")

    if valuation_date is None:
        valuation_date = date.today()

    valuation_date = pd.Timestamp(valuation_date)

    if valuation_date > pd.Timestamp.today().normalize():
        raise ValueError("Valuation date cannot be in the future.")

    if ytm is not None:
        ytm = safe_float(ytm, default=np.nan)

        if not np.isfinite(ytm):
            raise ValueError("Enter a valid YTM.")

        if ytm < 0 or ytm > 1:
            raise ValueError("YTM must be entered as a decimal between 0 and 1.")

    maturity_min = max(0, maturity_years - maturity_tolerance)
    maturity_max = maturity_years + maturity_tolerance

    con = duckdb.connect()

    try:
        if ytm is None:

            query = """
                WITH latest_records AS (
                    SELECT
                        *,
                        ROW_NUMBER() OVER (
                            PARTITION BY cusip_id
                            ORDER BY trade_date DESC
                        ) AS rn
                    FROM read_parquet(?)
                    WHERE CAST(trade_date AS DATE) < ?
                ),

                latest_bonds AS (
                    SELECT *
                    FROM latest_records
                    WHERE rn = 1
                )

                SELECT *
                FROM latest_bonds
                WHERE previous_maturity BETWEEN ? AND ?
                ORDER BY
                    ABS(previous_maturity - ?) ASC
                LIMIT ?
            """

            params = [
                str(SOURCE_PATH),
                valuation_date.date(),
                maturity_min,
                maturity_max,
                maturity_years,
                limit,
            ]

        else:

            query = """
                WITH latest_records AS (
                    SELECT
                        *,
                        ROW_NUMBER() OVER (
                            PARTITION BY cusip_id
                            ORDER BY trade_date DESC
                        ) AS rn
                    FROM read_parquet(?)
                    WHERE CAST(trade_date AS DATE) < ?
                ),

                latest_bonds AS (
                    SELECT *
                    FROM latest_records
                    WHERE rn = 1
                )

                SELECT *
                FROM latest_bonds
                WHERE previous_maturity BETWEEN ? AND ?
                  AND previous_ytm BETWEEN ? AND ?
                ORDER BY
                    ABS(previous_maturity - ?) +
                    10 * ABS(previous_ytm - ?) ASC
                LIMIT ?
            """

            params = [
                str(SOURCE_PATH),
                valuation_date.date(),
                maturity_min,
                maturity_max,
                ytm - ytm_tolerance,
                ytm + ytm_tolerance,
                maturity_years,
                ytm,
                limit,
            ]

        results = con.execute(query, params).df()

        if results.empty:
            return results

        return results

    finally:
        con.close()
# ============================================================
# BOND VALUATION ENGINE
# ============================================================

def estimate_bond_value(cusip, valuation_date):

    valuation_date = pd.Timestamp(valuation_date)

    # --------------------------------------------------------
    # 1. VALIDATE INPUTS
    # --------------------------------------------------------

    if valuation_date > pd.Timestamp.today().normalize():
        raise ValueError("Future valuation dates are not allowed.")

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model file is missing.")

    if not SOURCE_PATH.exists():
        raise FileNotFoundError("Bond dataset is missing.")

    if not MARKET_PATH.exists():
        raise FileNotFoundError("Market data file is missing.")

    # --------------------------------------------------------
    # 2. LOAD MODEL AND MARKET DATA
    # --------------------------------------------------------

    model = load_model()
    market_data = load_market_data()

    # --------------------------------------------------------
    # 3. GET LATEST STRICTLY PRIOR BOND TRANSACTION
    # --------------------------------------------------------

    history = get_bond_history(cusip, valuation_date)

    last_trade_date = pd.Timestamp(history["trade_date"])

    days_since_last_trade = (
        valuation_date - last_trade_date
    ).days

    if days_since_last_trade <= 0:
        raise ValueError(
            "A strictly earlier transaction is required for valuation."
        )

        # --------------------------------------------------------
    # 4. EXTRACT HISTORICAL BOND FEATURES
    # --------------------------------------------------------

    def get_history_value(*keys, default=0.0):
        for key in keys:
            value = history.get(key)

            if value is not None:
                result = safe_float(value, default=np.nan)

                if np.isfinite(result):
                    return result

        return default

    last_price = get_history_value(
        "pr",
        "target_price",
        "last_observed_price",
        "previous_price",
        default=np.nan,
    )

    previous_ytm = get_history_value(
        "previous_ytm",
        "ytm",
    )

    previous_maturity = get_history_value(
        "previous_maturity",
        "bond_maturity",
    )

    previous_duration = get_history_value(
        "previous_duration",
        "mod_dur",
        default=np.nan,
    )

    previous_convexity = get_history_value(
        "previous_convexity",
        "convexity",
    )

    previous_credit_spread = get_history_value(
        "previous_credit_spread",
        "credit_spread",
    )

    previous_trade_count = get_history_value(
        "previous_trade_count",
        "trade_count",
    )

    previous_qvolume = get_history_value(
        "previous_qvolume",
        "qvolume",
    )

    previous_dvolume = get_history_value(
        "previous_dvolume",
        "dvolume",
    )

    previous_bid = get_history_value(
        "previous_bid",
        "bid",
    )

    previous_ask = get_history_value(
        "previous_ask",
        "ask",
    )

    previous_bond_age = get_history_value(
        "previous_bond_age",
        "bond_age",
    )

    previous_amount = get_history_value(
        "previous_amount",
        "bond_amt_outstanding",
    )

    if not np.isfinite(last_price) or last_price <= 0:
        raise ValueError("Historical bond price is invalid.")

    if not np.isfinite(previous_duration) or previous_duration < 0:
        raise ValueError("Bond duration is missing or invalid.")

    # --------------------------------------------------------
    # 5. GET MARKET YIELD
    # --------------------------------------------------------
    market_yield_at_valuation = get_market_yield(
    market_data,
    valuation_date,
)
    market_yield_at_trade = get_market_yield(
    market_data,
    last_trade_date,
)

    market_rate_change = (
        market_yield_at_valuation - market_yield_at_trade
    )

    # --------------------------------------------------------
    # 6. MARKET-ADJUSTED BASELINE
    # --------------------------------------------------------

    baseline_price = last_price * (
        1
        - previous_duration * market_rate_change
        + 0.5 * previous_convexity * (market_rate_change ** 2)
    )

    if not np.isfinite(baseline_price) or baseline_price <= 0:
        raise ValueError("Market-adjusted baseline is invalid.")

    # --------------------------------------------------------
    # 7. BUILD MODEL INPUT FEATURES
    # --------------------------------------------------------

    feature_values = {
        "last_observed_price": last_price,
        "days_since_last_trade": days_since_last_trade,
        "previous_ytm": previous_ytm,
        "previous_maturity": previous_maturity,
        "previous_duration": previous_duration,
        "previous_convexity": previous_convexity,
        "previous_credit_spread": previous_credit_spread,
        "previous_trade_count": previous_trade_count,
        "previous_qvolume": previous_qvolume,
        "previous_dvolume": previous_dvolume,
        "previous_bid": previous_bid,
        "previous_ask": previous_ask,
        "previous_bond_age": previous_bond_age,
        "previous_amount": previous_amount,
        "market_yield_at_valuation": market_yield_at_valuation,
        "market_rate_change_since_trade": market_rate_change,
    }

    model_input = pd.DataFrame(
        [[feature_values[column] for column in FEATURES]],
        columns=FEATURES,
    )

    model_input = model_input.replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0)

    # --------------------------------------------------------
    # 8. PREDICT ML RESIDUAL
    # --------------------------------------------------------

    predicted_residual = float(
        np.asarray(model.predict(model_input)).reshape(-1)[0]
    )
    if not np.isfinite(predicted_residual):
        raise ValueError("Model produced an invalid price estimate.")
    
    # --------------------------------------------------------
    # 9. FINAL ESTIMATED PRICE
    # --------------------------------------------------------

    predicted_price = baseline_price + predicted_residual

    if not np.isfinite(predicted_price) or predicted_price <= 0:
        raise ValueError("Final estimated bond price is invalid.")

    # --------------------------------------------------------
    # 10. UNCERTAINTY INTERVALS
    # --------------------------------------------------------

    lower_90 = predicted_price - Q90
    upper_90 = predicted_price + Q90

    lower_95 = predicted_price - Q95
    upper_95 = predicted_price + Q95

    # --------------------------------------------------------
    # 11. STALENESS ASSESSMENT
    # --------------------------------------------------------

    staleness, staleness_description = assess_staleness(
        days_since_last_trade
    )

    # --------------------------------------------------------
    # 12. RECENT TRANSACTION HISTORY
    # --------------------------------------------------------

    recent_history = get_recent_transaction_history(
        cusip,
        valuation_date,
        limit=10,
    )

    # --------------------------------------------------------
    # 13. RETURN RESULTS
    # --------------------------------------------------------

    return {
        "cusip": cusip,
        "valuation_date": valuation_date.date(),
        "last_trade_date": last_trade_date.date(),
        "days_since_last_trade": days_since_last_trade,

        "last_observed_price": last_price,
        "market_adjusted_baseline": baseline_price,
        "model_adjustment": predicted_residual,
        "predicted_residual": predicted_residual,

        "predicted_price": predicted_price,

        "lower_90": lower_90,
        "upper_90": upper_90,
        "lower_95": lower_95,
        "upper_95": upper_95,

        "market_yield_at_valuation": market_yield_at_valuation,
        "market_rate_change": market_rate_change,

        "previous_trade_count": previous_trade_count,
        "previous_qvolume": previous_qvolume,
        "previous_dvolume": previous_dvolume,

        "staleness": staleness,
        "staleness_description": staleness_description,

        "recent_history": recent_history,
    }
# ============================================================
# STREAMLIT INVESTOR INTERFACE
# ============================================================

st.set_page_config(
    page_title="BondIQ | Bond Valuation",
    page_icon="📊",
    layout="wide",
)

st.title("BondIQ")
st.subheader("Illiquid Corporate Bond Valuation")

st.write(
    """
    Estimate the value of a corporate bond using historical
    transaction information, market movements and machine learning.
    """
)

st.divider()

# ------------------------------------------------------------
# INPUT FORM
# ------------------------------------------------------------

st.header("1. Enter Bond Details")

with st.form("bond_search_form"):

    col1, col2 = st.columns(2)

    with col1:
        maturity_years = st.number_input(
            "Remaining maturity (years)",
            min_value=0.1,
            max_value=100.0,
            value=5.0,
            step=0.5,
        )

        use_ytm = st.checkbox(
            "I know the approximate YTM"
        )

        ytm_percent = None

        if use_ytm:
            ytm_percent = st.number_input(
                "YTM (%)",
                min_value=0.0,
                max_value=100.0,
                value=6.5,
                step=0.1,
            )

    with col2:
        valuation_date = st.date_input(
            "Valuation date",
            value=date(2025, 10, 31),
            max_value=date.today(),
        )

        face_value = st.number_input(
            "Face value ($)",
            min_value=1.0,
            value=1000.0,
            step=100.0,
        )

    submitted = st.form_submit_button(
        "Find matching bonds",
        type="primary",
    )


# ------------------------------------------------------------
# SEARCH MATCHING BONDS
# ------------------------------------------------------------

if submitted:

    try:
        search_ytm = (
            ytm_percent / 100
            if use_ytm and ytm_percent is not None
            else None
        )

        results = search_bonds_by_details(
            maturity_years=maturity_years,
            ytm=search_ytm,
            valuation_date=valuation_date,
        )

        st.session_state["bond_search_results"] = results
        st.session_state["bond_search_date"] = valuation_date
        st.session_state["bond_search_maturity"] = maturity_years
        st.session_state["bond_search_ytm"] = search_ytm
        st.session_state["bond_face_value"] = face_value

        st.session_state.pop("bond_valuation_result", None)

    except Exception as e:
        st.error(f"Bond search failed: {e}")


# ------------------------------------------------------------
# DISPLAY MATCHING BONDS
# ------------------------------------------------------------

results = st.session_state.get("bond_search_results")

if results is not None:

    if results.empty:

        st.warning(
            "No matching bonds were found. Try increasing the "
            "maturity range or removing the YTM filter."
        )

    else:

        st.header("2. Matching Bonds")

        st.write(
            f"Found {len(results)} matching bonds based on "
            "the available historical information."
        )

        display_columns = [
            "cusip_id",
            "trade_date",
            "previous_maturity",
            "previous_ytm",
            "pr",
            "trade_count",
            "dvolume",
        ]

        available_columns = [
            col for col in display_columns
            if col in results.columns
        ]

        st.dataframe(
            results[available_columns],
            use_container_width=True,
            hide_index=True,
        )

        # ----------------------------------------------------
        # SELECT A BOND
        # ----------------------------------------------------

        def bond_label(index):

            row = results.iloc[index]

            cusip = str(row["cusip_id"])

            return (
                f"Bond ending {cusip[-4:]} | "
                f"Maturity: {safe_float(row.get('previous_maturity')):.2f} years | "
                f"YTM: {safe_float(row.get('previous_ytm')) * 100:.2f}%"
            )

        selected_index = st.selectbox(
            "Select the closest matching bond",
            options=list(range(len(results))),
            format_func=bond_label,
            key="selected_bond_index",
        )

        selected_bond = results.iloc[selected_index]

        selected_cusip = str(selected_bond["cusip_id"])

        st.caption(
            "CUSIP is used internally to retrieve historical transactions. "
            "You do not need to enter it manually."
        )

        # ----------------------------------------------------
        # RUN VALUATION
        # ----------------------------------------------------

        if st.button(
            "Estimate selected bond value",
            type="primary",
        ):

            try:

                with st.spinner("Estimating bond value..."):

                    valuation = estimate_bond_value(
                        selected_cusip,
                        st.session_state["bond_search_date"],
                    )

                    st.session_state["bond_valuation_result"] = valuation
                    st.session_state["valued_cusip"] = selected_cusip

            except Exception as e:
                st.error(f"Valuation failed: {e}")


# ------------------------------------------------------------
# DISPLAY VALUATION RESULTS
# ------------------------------------------------------------

valuation = st.session_state.get("bond_valuation_result")

if (
    valuation is not None
    and valuation["cusip"] == st.session_state.get("valued_cusip")
):

    st.divider()

    st.header("3. Bond Valuation Results")

    face_value = st.session_state.get(
        "bond_face_value",
        1000.0,
    )

    estimated_price = valuation["predicted_price"]

    estimated_value = (
        estimated_price * face_value / 100
    )

    lower_90_value = (
        valuation["lower_90"] * face_value / 100
    )

    upper_90_value = (
        valuation["upper_90"] * face_value / 100
    )

    lower_95_value = (
        valuation["lower_95"] * face_value / 100
    )

    upper_95_value = (
        valuation["upper_95"] * face_value / 100
    )

    # --------------------------------------------------------
    # MAIN VALUATION METRICS
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Estimated bond price",
        f"{estimated_price:.4f}",
        help="Clean price expressed as a percentage of par value.",
    )

    col2.metric(
        f"Estimated value (${face_value:,.0f} face value)",
        f"${estimated_value:,.2f}",
    )

    col3.metric(
        "Days since last transaction",
        valuation["days_since_last_trade"],
    )

    st.caption(
        "The estimated dollar value is calculated by scaling "
        "the clean price to the entered face value. It excludes "
        "accrued interest."
    )

    # --------------------------------------------------------
    # UNCERTAINTY
    # --------------------------------------------------------

    st.subheader("Prediction uncertainty")

    col1, col2 = st.columns(2)

    with col1:

        st.write("90% prediction interval")

        st.write(
            f"Price: {valuation['lower_90']:.4f} – "
            f"{valuation['upper_90']:.4f}"
        )

        st.write(
            f"Estimated value: ${lower_90_value:,.2f} – "
            f"${upper_90_value:,.2f}"
        )

    with col2:

        st.write("95% prediction interval")

        st.write(
            f"Price: {valuation['lower_95']:.4f} – "
            f"{valuation['upper_95']:.4f}"
        )

        st.write(
            f"Estimated value: ${lower_95_value:,.2f} – "
            f"${upper_95_value:,.2f}"
        )

    st.caption(
        "These intervals currently use global calibration radii. "
        "Their coverage across different liquidity and staleness "
        "groups still needs validation."
    )

    # --------------------------------------------------------
    # STALENESS AND TRADING ACTIVITY
    # --------------------------------------------------------

    st.subheader("Trading activity and data freshness")

    st.write(
        f"**Assessment:** {valuation['staleness']}"
    )

    st.write(
        valuation["staleness_description"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Previous trade count",
        f"{valuation['previous_trade_count']:.0f}",
    )

    col2.metric(
        "Previous dollar volume",
        f"{valuation['previous_dvolume']:.4f}",
    )

    col3.metric(
        "Previous quantity volume",
        f"{valuation['previous_qvolume']:.4f}",
    )

    if valuation["staleness"] == "Highly stale":

        st.warning(
            "The latest historical transaction is old. "
            "Treat this estimate with additional caution."
        )

    elif valuation["staleness"] == "Moderately stale":

        st.info(
            "Trading activity is limited. Review the uncertainty "
            "interval before using this estimate."
        )

    # --------------------------------------------------------
    # VALUATION BREAKDOWN
    # --------------------------------------------------------

    st.subheader("Valuation breakdown")

    breakdown = pd.DataFrame(
        {
            "Component": [
                "Last observed transaction price",
                "Market-adjusted baseline",
                "Machine learning residual adjustment",
                "Final estimated price",
            ],
            "Price": [
                valuation["last_observed_price"],
                valuation["market_adjusted_baseline"],
                valuation["predicted_residual"],
                valuation["predicted_price"],
            ],
        }
    )

    st.dataframe(
        breakdown,
        use_container_width=True,
        hide_index=True,
    )

    st.write(
        f"**Market yield at valuation date:** "
        f"{valuation['market_yield_at_valuation']:.4f}"
    )

    st.write(
        f"**Market rate change since last transaction:** "
        f"{valuation['market_rate_change']:.6f}"
    )

    st.write(
        f"**Last transaction date:** "
        f"{valuation['last_trade_date']}"
    )

    # --------------------------------------------------------
    # RECENT TRANSACTION HISTORY
    # --------------------------------------------------------

    st.subheader("Recent transaction history")

    recent_history = valuation["recent_history"]

    if recent_history.empty:

        st.info("No earlier transaction history was found.")

    else:

        st.dataframe(
            recent_history,
            use_container_width=True,
            hide_index=True,
        )

    # --------------------------------------------------------
    # DOWNLOAD VALUATION
    # --------------------------------------------------------

    st.subheader("Export valuation")

    export_data = pd.DataFrame(
        [
            {
                "CUSIP": valuation["cusip"],
                "Valuation Date": valuation["valuation_date"],
                "Estimated Price": valuation["predicted_price"],
                "Estimated Value": estimated_value,
                "90% Lower Price": valuation["lower_90"],
                "90% Upper Price": valuation["upper_90"],
                "95% Lower Price": valuation["lower_95"],
                "95% Upper Price": valuation["upper_95"],
                "Days Since Last Trade": valuation["days_since_last_trade"],
                "Staleness": valuation["staleness"],
            }
        ]
    )

    st.download_button(
        label="Download valuation report (CSV)",
        data=export_data.to_csv(index=False),
        file_name="bondiq_valuation.csv",
        mime="text/csv",
    )

    # --------------------------------------------------------
    # IMPORTANT LIMITATIONS
    # --------------------------------------------------------

    with st.expander("Important limitations"):

        st.write(
            """
            - Bond matching is based on remaining maturity and
              optionally yield to maturity, not issuer or coupon.
            - The model requires historical transaction data for
              a matching bond.
            - Face value is used only to scale the estimated
              clean price; it is not a model input.
            - Estimated value excludes accrued interest.
            - Prediction intervals use global calibration values
              and require subgroup calibration testing.
            - Trading activity indicators are not a validated
              numerical liquidity score.
            - This estimate is not a guaranteed executable market
              price or independently verified fair value.
            """
        )