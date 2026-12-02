from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass
class CampaignInputs:
    eligible_customers: int
    targeting_percentage: float
    campaign_cost_per_customer: float
    incremental_conversion_rate: float
    average_incremental_revenue: float
    contribution_margin: float


def validate_inputs(inputs: CampaignInputs) -> None:
    if inputs.eligible_customers <= 0:
        raise ValueError("Eligible customers must be greater than zero.")

    if not 0 < inputs.targeting_percentage <= 100:
        raise ValueError("Targeting percentage must be between 0 and 100.")

    if inputs.campaign_cost_per_customer < 0:
        raise ValueError("Campaign cost cannot be negative.")

    if not 0 <= inputs.incremental_conversion_rate <= 100:
        raise ValueError("Incremental conversion rate must be between 0 and 100.")

    if inputs.average_incremental_revenue < 0:
        raise ValueError("Incremental revenue cannot be negative.")

    if not 0 <= inputs.contribution_margin <= 100:
        raise ValueError("Contribution margin must be between 0 and 100.")


def calculate_campaign_impact(inputs: CampaignInputs) -> dict:
    validate_inputs(inputs)

    targeted_customers = round(
        inputs.eligible_customers
        * inputs.targeting_percentage / 100
    )

    campaign_cost = (
        targeted_customers
        * inputs.campaign_cost_per_customer
    )

    incremental_customers = round(
        targeted_customers
        * inputs.incremental_conversion_rate / 100
    )

    incremental_revenue = (
        incremental_customers
        * inputs.average_incremental_revenue
    )

    contribution_profit = (
        incremental_revenue
        * inputs.contribution_margin / 100
    )

    net_campaign_profit = contribution_profit - campaign_cost

    romi = (
        (contribution_profit - campaign_cost) / campaign_cost * 100
        if campaign_cost > 0 else None
    )

    break_even_conversion_rate = (
        campaign_cost
        / (
            targeted_customers
            * inputs.average_incremental_revenue
            * inputs.contribution_margin / 100
        )
        * 100
        if targeted_customers > 0
        and inputs.average_incremental_revenue > 0
        and inputs.contribution_margin > 0
        else None
    )

    return {
        "eligible_customers": inputs.eligible_customers,
        "targeted_customers": targeted_customers,
        "campaign_cost": round(campaign_cost, 2),
        "incremental_customers": incremental_customers,
        "incremental_revenue": round(incremental_revenue, 2),
        "contribution_profit": round(contribution_profit, 2),
        "net_campaign_profit": round(net_campaign_profit, 2),
        "romi_percentage": round(romi, 2) if romi is not None else None,
        "break_even_conversion_rate": (
            round(break_even_conversion_rate, 2)
            if break_even_conversion_rate is not None
            else None
        ),
    }



if __name__ == "__main__":

    base_inputs = {
        "eligible_customers": 10000,
        "targeting_percentage": 20,
        "campaign_cost_per_customer": 2.00,
        "average_incremental_revenue": 150.00,
        "contribution_margin": 30.0,
    }

    scenarios = {
        "Conservative": 1.0,
        "Expected": 2.0,
        "Optimistic": 5.0,
    }

    scenario_results = []

    for scenario_name, conversion_rate in scenarios.items():

        inputs = CampaignInputs(
            **base_inputs,
            incremental_conversion_rate=conversion_rate
        )

        results = calculate_campaign_impact(inputs)

        results["scenario"] = scenario_name
        results["incremental_conversion_rate"] = conversion_rate

        scenario_results.append(results)

    results_df = pd.DataFrame(scenario_results)

    display_columns = [
        "scenario",
        "targeted_customers",
        "incremental_conversion_rate",
        "incremental_customers",
        "campaign_cost",
        "incremental_revenue",
        "contribution_profit",
        "net_campaign_profit",
        "romi_percentage",
        "break_even_conversion_rate",
    ]

    print("\nEDIP CAMPAIGN SCENARIO ANALYSIS")
    print("=" * 75)

    print(
        results_df[display_columns].to_string(
            index=False
        )
    )

    output_path = ROOT_DIR / "docs" / "campaign_scenario_analysis.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_df[display_columns].to_csv(
        output_path,
        index=False
    )

    print(f"\nScenario results saved to: {output_path}")
    print("\nSCENARIO ANALYSIS COMPLETED.")

