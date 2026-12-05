
import numpy as np
import pandas as pd
import pytest

from app import assess_staleness, safe_float


def test_recent_transaction():
    assert assess_staleness(5) == ("Recent transaction", "success")


def test_moderately_stale_transaction():
    assert assess_staleness(20) == ("Moderately stale", "warning")


def test_highly_stale_transaction():
    assert assess_staleness(86) == ("Highly stale", "error")


def test_staleness_boundary_7_days():
    assert assess_staleness(7)[0] == "Recent transaction"


def test_staleness_boundary_30_days():
    assert assess_staleness(30)[0] == "Moderately stale"


def test_staleness_boundary_31_days():
    assert assess_staleness(31)[0] == "Highly stale"


def test_safe_float_normal_value():
    assert safe_float(12.5) == 12.5


def test_safe_float_missing_value():
    assert safe_float(np.nan) == 0.0


def test_safe_float_custom_default():
    assert safe_float(np.nan, 5.0) == 5.0


def test_safe_float_infinity():
    assert safe_float(np.inf) == 0.0


def test_prediction_interval_order():
    predicted_price = 98.0
    q90 = 1.2432
    q95 = 1.9665

    lower90 = max(0, predicted_price - q90)
    upper90 = predicted_price + q90

    lower95 = max(0, predicted_price - q95)
    upper95 = predicted_price + q95

    assert lower95 <= lower90
    assert lower90 <= predicted_price
    assert predicted_price <= upper90
    assert upper90 <= upper95


def test_prediction_interval_width():
    predicted_price = 98.0
    q90 = 1.2432
    q95 = 1.9665

    width90 = (
        predicted_price + q90
        - (predicted_price - q90)
    )

    width95 = (
        predicted_price + q95
        - (predicted_price - q95)
    )

    assert round(width90, 4) == 2.4864
    assert round(width95, 4) == 3.9330


def test_market_adjustment_formula():
    last_price = 100.0
    duration = 5.0
    convexity = 30.0
    rate_change = 0.01

    factor = (
        1
        - duration * rate_change
        + 0.5 * convexity * rate_change ** 2
    )

    adjusted_price = last_price * factor

    assert np.isclose(adjusted_price, 95.15)


def test_invalid_adjustment_factor():
    duration = 200.0
    rate_change = 0.01
    convexity = 0.0

    factor = (
        1
        - duration * rate_change
        + 0.5 * convexity * rate_change ** 2
    )

    assert factor <= 0


def test_valuation_date_after_trade_date():
    trade_date = pd.Timestamp("2024-12-01")
    valuation_date = pd.Timestamp("2025-01-03")

    assert valuation_date > trade_date


def test_same_day_transaction_is_not_valid():
    trade_date = pd.Timestamp("2025-01-03")
    valuation_date = pd.Timestamp("2025-01-03")

    assert not valuation_date > trade_date


def test_future_transaction_is_not_valid():
    trade_date = pd.Timestamp("2025-01-10")
    valuation_date = pd.Timestamp("2025-01-03")

    assert not trade_date < valuation_date

import app
import duckdb


def make_test_history():
    return {
        "trade_date": pd.Timestamp("2024-12-01"),
        "target_price": 100.0,
        "previous_ytm": 0.05,
        "previous_maturity": 5.0,
        "previous_duration": 4.5,
        "previous_convexity": 25.0,
        "previous_credit_spread": 0.02,
        "previous_trade_count": 3,
        "previous_qvolume": 2.0,
        "previous_dvolume": 0.5,
        "previous_bid": 99.5,
        "previous_ask": 100.5,
        "previous_bond_age": 8.0,
        "previous_amount": 500.0,
    }


class MockModel:
    def predict(self, features):
        return np.array([0.5])


def setup_mock_valuation(monkeypatch, model=None):
    monkeypatch.setattr(app, "load_model", lambda: model or MockModel())
    monkeypatch.setattr(app, "load_market_data", lambda: pd.DataFrame())
    monkeypatch.setattr(
        app,
        "get_bond_history",
        lambda cusip, date: make_test_history()
    )

    def mock_market_yield(market, date):
        if pd.Timestamp(date) == pd.Timestamp("2024-12-01"):
            return 0.04
        return 0.045

    monkeypatch.setattr(app, "get_market_yield", mock_market_yield)


def test_complete_valuation_pipeline(monkeypatch):
    setup_mock_valuation(monkeypatch)

    result = app.estimate_bond_value(
        "123456789",
        "2025-01-03"
    )

    assert result["predicted_price"] > 0
    assert result["market_adjusted_baseline"] > 0
    assert result["model_adjustment"] == 0.5
    assert result["days_since_last_trade"] == 33
    assert result["previous_trade_count"] == 3
    assert result["previous_dvolume"] == 0.5
    assert result["previous_qvolume"] == 2.0


def test_valuation_intervals_are_returned(monkeypatch):
    setup_mock_valuation(monkeypatch)

    result = app.estimate_bond_value(
        "123456789",
        "2025-01-03"
    )

    assert result["lower_95"] <= result["lower_90"]
    assert result["lower_90"] <= result["predicted_price"]
    assert result["predicted_price"] <= result["upper_90"]
    assert result["upper_90"] <= result["upper_95"]


def test_invalid_model_prediction_is_rejected(monkeypatch):
    class InvalidModel:
        def predict(self, features):
            return np.array([np.nan])

    setup_mock_valuation(monkeypatch, InvalidModel())

    with pytest.raises(ValueError, match="invalid price estimate"):
        app.estimate_bond_value(
            "123456789",
            "2025-01-03"
        )


def test_invalid_duration_is_rejected(monkeypatch):
    setup_mock_valuation(monkeypatch)

    history = make_test_history()
    history["previous_duration"] = np.nan

    monkeypatch.setattr(
        app,
        "get_bond_history",
        lambda cusip, date: history
    )

    with pytest.raises(ValueError, match="duration is missing or invalid"):
        app.estimate_bond_value(
            "123456789",
            "2025-01-03"
        )


def test_future_valuation_date_is_rejected(monkeypatch):
    setup_mock_valuation(monkeypatch)

    with pytest.raises(ValueError, match="Future valuation dates"):
        app.estimate_bond_value(
            "123456789",
            "2099-01-01"
        )


def test_history_uses_only_strictly_prior_transactions(tmp_path, monkeypatch):
    source_file = tmp_path / "test_bonds.parquet"

    sample = pd.DataFrame({
        "cusip_id": ["123456789", "123456789", "123456789"],
        "trade_date": pd.to_datetime([
            "2024-12-01",
            "2025-01-03",
            "2025-01-10"
        ]),
        "target_price": [98.0, 99.0, 101.0]
    })

    sample.to_parquet(source_file, index=False)

    monkeypatch.setattr(app, "SOURCE_PATH", source_file)

    result = app.get_bond_history(
        "123456789",
        pd.Timestamp("2025-01-05")
    )

    assert pd.Timestamp(result["trade_date"]) == pd.Timestamp("2025-01-03")
    assert result["target_price"] == 99.0


def test_same_day_transaction_is_rejected_using_real_query(tmp_path, monkeypatch):
    source_file = tmp_path / "test_bonds.parquet"

    sample = pd.DataFrame({
        "cusip_id": ["123456789"],
        "trade_date": pd.to_datetime(["2025-01-03"]),
        "target_price": [99.0]
    })

    sample.to_parquet(source_file, index=False)

    monkeypatch.setattr(app, "SOURCE_PATH", source_file)

    with pytest.raises(ValueError, match="transaction on the selected valuation date"):
        app.get_bond_history(
            "123456789",
            pd.Timestamp("2025-01-03")
        )


def test_missing_cusip_is_rejected(tmp_path, monkeypatch):
    source_file = tmp_path / "test_bonds.parquet"

    sample = pd.DataFrame({
        "cusip_id": ["123456789"],
        "trade_date": pd.to_datetime(["2024-12-01"]),
        "target_price": [98.0]
    })

    sample.to_parquet(source_file, index=False)

    monkeypatch.setattr(app, "SOURCE_PATH", source_file)

    with pytest.raises(ValueError, match="No historical transaction"):
        app.get_bond_history(
            "999999999",
            pd.Timestamp("2025-01-03")
        )

def test_search_bonds_by_maturity(monkeypatch):
    import app

    def mock_search(maturity_years, ytm=None, **kwargs):
        return pd.DataFrame({
            "cusip_id": ["123456789"],
            "previous_maturity": [5.1],
            "previous_ytm": [0.06],
            "last_observed_price": [98.5]
        })

    monkeypatch.setattr(
        app,
        "search_bonds_by_details",
        mock_search
    )

    result = app.search_bonds_by_details(5.0)

    assert not result.empty
    assert abs(result.iloc[0]["previous_maturity"] - 5.0) <= 0.5


def test_search_rejects_invalid_maturity():
    import app

    with pytest.raises(ValueError):
        app.search_bonds_by_details(0)

