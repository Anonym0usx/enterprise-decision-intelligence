
import pytest

from src.analytics.campaign_impact_simulator import (
    CampaignInputs,
    calculate_campaign_impact,
)


def make_inputs(**overrides):
    values = {
        "eligible_customers": 10000,
        "targeting_percentage": 20,
        "campaign_cost_per_customer": 2.0,
        "incremental_conversion_rate": 2.0,
        "average_incremental_revenue": 150.0,
        "contribution_margin": 30.0,
    }

    values.update(overrides)
    return CampaignInputs(**values)


def test_expected_campaign_calculation():
    result = calculate_campaign_impact(make_inputs())

    assert result["targeted_customers"] == 2000
    assert result["incremental_customers"] == 40
    assert result["campaign_cost"] == 4000
    assert result["incremental_revenue"] == 6000
    assert result["contribution_profit"] == 1800
    assert result["net_campaign_profit"] == -2200
    assert result["romi_percentage"] == -55


def test_zero_conversion():
    result = calculate_campaign_impact(
        make_inputs(incremental_conversion_rate=0)
    )

    assert result["incremental_customers"] == 0
    assert result["incremental_revenue"] == 0
    assert result["net_campaign_profit"] == -4000


def test_zero_campaign_cost():
    result = calculate_campaign_impact(
        make_inputs(campaign_cost_per_customer=0)
    )

    assert result["campaign_cost"] == 0
    assert result["net_campaign_profit"] == 1800
    assert result["romi_percentage"] is None


def test_break_even_conversion():
    result = calculate_campaign_impact(
        make_inputs(incremental_conversion_rate=4.4444444444)
    )

    assert result["break_even_conversion_rate"] == 4.44
    assert result["net_campaign_profit"] == 5


@pytest.mark.parametrize(
    "overrides",
    [
        {"eligible_customers": 0},
        {"targeting_percentage": 0},
        {"targeting_percentage": 101},
        {"campaign_cost_per_customer": -1},
        {"incremental_conversion_rate": -1},
        {"incremental_conversion_rate": 101},
        {"average_incremental_revenue": -1},
        {"contribution_margin": -1},
        {"contribution_margin": 101},
    ],
)
def test_invalid_inputs(overrides):
    with pytest.raises(ValueError):
        calculate_campaign_impact(make_inputs(**overrides))
