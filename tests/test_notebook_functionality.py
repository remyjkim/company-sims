# ABOUTME: Tests for marimo notebook functionality and visualization modules
# ABOUTME: Verifies models run, charts generate, and all components work correctly

import sys
import os

# Add project directories to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'models'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'visualization'))

import pytest
import numpy as np

from macbook_financial_model import (
    MacBookFinancialModel,
    MacBookParameters,
    ObjectiveType
)
from workforce_planning_model import (
    WorkforcePlanningModel,
    HRParameters,
    HRObjectiveType
)
from charts import (
    create_production_sales_charts,
    create_income_statement_chart,
    create_balance_sheet_chart,
    create_cashflow_chart,
    calculate_macbook_kpis,
    create_headcount_by_division_chart,
    create_headcount_by_level_chart,
    create_hiring_plan_chart,
    create_hr_cost_chart,
    create_productivity_chart,
    calculate_workforce_kpis,
)


class TestMacBookModel:
    """Test MacBook financial model functionality"""

    def test_model_initialization(self):
        """Test that model initializes correctly with default parameters"""
        params = MacBookParameters()
        model = MacBookFinancialModel(params)

        assert model.T == 4  # 4 quarters
        assert model.P == 3  # 3 products
        assert model.params == params

    def test_model_solves_with_max_net_income(self):
        """Test model solves successfully with maximize net income objective"""
        model = MacBookFinancialModel()
        model.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)

        result = model.solve(verbose=False)

        assert result is not None
        assert model.problem.status in ['optimal', 'optimal_inaccurate']

    def test_model_solves_with_max_free_cash_flow(self):
        """Test model solves with maximize free cash flow objective"""
        model = MacBookFinancialModel()
        model.set_objective(ObjectiveType.MAXIMIZE_FREE_CASH_FLOW)

        result = model.solve(verbose=False)

        assert result is not None
        assert model.problem.status in ['optimal', 'optimal_inaccurate']

    def test_model_results_structure(self):
        """Test that results contain all expected fields"""
        model = MacBookFinancialModel()
        model.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)
        model.solve(verbose=False)

        results = model.get_results()

        # Check essential fields are present
        assert 'status' in results
        assert 'production' in results
        assert 'sales' in results
        assert 'revenue' in results
        assert 'net_income' in results
        assert 'cash' in results
        assert 'total_assets' in results

    def test_model_respects_constraints(self):
        """Test that solution respects key constraints"""
        params = MacBookParameters(min_cash_balance=500)
        model = MacBookFinancialModel(params)
        model.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)
        model.solve(verbose=False)

        results = model.get_results()

        # Check cash balance constraint
        assert np.all(results['cash'] >= 500 - 1e-3)  # Allow small numerical error

        # Check production is non-negative
        assert np.all(results['production'] >= -1e-6)

        # Check sales is non-negative
        assert np.all(results['sales'] >= -1e-6)

    def test_different_parameters_produce_different_results(self):
        """Test that changing parameters changes the solution"""
        # Model 1 with default parameters
        model1 = MacBookFinancialModel()
        model1.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)
        model1.solve(verbose=False)
        results1 = model1.get_results()

        # Model 2 with different parameters
        params2 = MacBookParameters(fixed_operating_costs=1000)
        model2 = MacBookFinancialModel(params2)
        model2.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)
        model2.solve(verbose=False)
        results2 = model2.get_results()

        # Results should be different
        assert not np.allclose(results1['net_income'], results2['net_income'])


class TestWorkforceModel:
    """Test Workforce planning model functionality"""

    def test_model_initialization(self):
        """Test that model initializes correctly"""
        params = HRParameters()
        model = WorkforcePlanningModel(params)

        assert model.T == 4  # 4 quarters
        assert model.D == 6  # 6 divisions
        assert model.L == 7  # 7 levels

    def test_model_solves_with_minimize_cost(self):
        """Test model solves with minimize cost objective"""
        model = WorkforcePlanningModel()
        model.set_objective(HRObjectiveType.MINIMIZE_TOTAL_COST)
        model.add_constraint(model.effective_productivity.sum() >= 30000)

        result = model.solve(verbose=False)

        assert result is not None
        assert model.problem.status in ['optimal', 'optimal_inaccurate']

    def test_model_solves_with_maximize_productivity(self):
        """Test model solves with maximize productivity objective"""
        model = WorkforcePlanningModel()
        model.set_objective(HRObjectiveType.MAXIMIZE_PRODUCTIVITY)

        result = model.solve(verbose=False)

        assert result is not None
        assert model.problem.status in ['optimal', 'optimal_inaccurate']

    def test_model_results_structure(self):
        """Test that results contain all expected fields"""
        model = WorkforcePlanningModel()
        model.set_objective(HRObjectiveType.BALANCED_SCORECARD)
        model.solve(verbose=False)

        results = model.get_results()

        # Check essential fields
        assert 'status' in results
        assert 'headcount' in results
        assert 'hires' in results
        assert 'total_by_division' in results
        assert 'total_hr_cost' in results
        assert 'effective_productivity' in results

    def test_engineering_ratio_constraint(self):
        """Test engineering ratio constraint is respected"""
        model = WorkforcePlanningModel()
        model.set_objective(HRObjectiveType.MAXIMIZE_PRODUCTIVITY)
        model.set_engineering_ratio(min_ratio=0.40)

        model.solve(verbose=False)
        results = model.get_results()

        # Check engineering ratio in final period
        eng_hc = results['total_by_division'][0, -1]
        total_hc = results['total_headcount'][-1]
        ratio = eng_hc / total_hc

        assert ratio >= 0.40 - 1e-3


class TestVisualizationFunctions:
    """Test visualization module functions"""

    @pytest.fixture
    def macbook_results(self):
        """Create sample MacBook results for testing"""
        model = MacBookFinancialModel()
        model.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)
        model.solve(verbose=False)
        return model.get_results()

    @pytest.fixture
    def workforce_results(self):
        """Create sample Workforce results for testing"""
        model = WorkforcePlanningModel()
        model.set_objective(HRObjectiveType.BALANCED_SCORECARD)
        model.solve(verbose=False)
        return model.get_results()

    def test_production_sales_charts_creation(self, macbook_results):
        """Test production and sales charts can be created"""
        product_names = ["MacBook Air M3", "MacBook Pro 14", "MacBook Pro 16"]

        prod_chart, sales_chart = create_production_sales_charts(
            macbook_results,
            product_names
        )

        assert prod_chart is not None
        assert sales_chart is not None
        assert hasattr(prod_chart, 'data')
        assert hasattr(sales_chart, 'data')

    def test_income_statement_chart_creation(self, macbook_results):
        """Test income statement chart can be created"""
        chart = create_income_statement_chart(macbook_results)

        assert chart is not None
        assert hasattr(chart, 'data')
        assert len(chart.data) > 0

    def test_balance_sheet_chart_creation(self, macbook_results):
        """Test balance sheet chart can be created"""
        chart = create_balance_sheet_chart(macbook_results)

        assert chart is not None
        assert hasattr(chart, 'data')

    def test_cashflow_chart_creation(self, macbook_results):
        """Test cash flow chart can be created"""
        chart = create_cashflow_chart(macbook_results)

        assert chart is not None
        assert hasattr(chart, 'data')

    def test_macbook_kpis_calculation(self, macbook_results):
        """Test MacBook KPIs are calculated correctly"""
        kpis = calculate_macbook_kpis(macbook_results)

        assert 'total_revenue' in kpis
        assert 'total_net_income' in kpis
        assert 'net_margin' in kpis
        assert 'roa' in kpis

        # Check values are reasonable
        assert kpis['total_revenue'] > 0
        assert kpis['net_margin'] >= 0
        assert kpis['net_margin'] <= 100

    def test_headcount_division_chart_creation(self, workforce_results):
        """Test headcount by division chart can be created"""
        divisions = ["Engineering", "Product & Design", "Sales & Marketing",
                    "Operations", "G&A", "Customer Support"]

        chart = create_headcount_by_division_chart(workforce_results, divisions)

        assert chart is not None
        assert hasattr(chart, 'data')

    def test_headcount_level_chart_creation(self, workforce_results):
        """Test headcount by level chart can be created"""
        levels = ["Junior", "Mid", "Senior", "Staff", "Manager", "Director", "Executive"]

        chart = create_headcount_by_level_chart(workforce_results, levels)

        assert chart is not None
        assert hasattr(chart, 'data')

    def test_hiring_plan_chart_creation(self, workforce_results):
        """Test hiring plan chart can be created"""
        chart = create_hiring_plan_chart(workforce_results)

        assert chart is not None
        assert hasattr(chart, 'data')

    def test_hr_cost_chart_creation(self, workforce_results):
        """Test HR cost chart can be created"""
        chart = create_hr_cost_chart(workforce_results)

        assert chart is not None
        assert hasattr(chart, 'data')

    def test_productivity_chart_creation(self, workforce_results):
        """Test productivity chart can be created"""
        chart = create_productivity_chart(workforce_results)

        assert chart is not None
        assert hasattr(chart, 'data')

    def test_workforce_kpis_calculation(self, workforce_results):
        """Test workforce KPIs are calculated correctly"""
        opening_hc = np.array([[800, 1500, 1200, 400, 300, 80, 20]] * 6)

        kpis = calculate_workforce_kpis(workforce_results, opening_hc)

        assert 'annual_hr_cost' in kpis
        assert 'annual_revenue' in kpis
        assert 'hr_roi' in kpis
        assert 'avg_headcount' in kpis

        # Check values are reasonable
        assert kpis['annual_hr_cost'] > 0
        assert kpis['avg_headcount'] > 0
        assert kpis['hr_roi'] > 0


class TestNotebookIntegration:
    """Integration tests for complete notebook workflow"""

    def test_macbook_workflow_end_to_end(self):
        """Test complete MacBook model workflow"""
        # Create parameters
        params = MacBookParameters(
            fixed_operating_costs=800,
            rd_costs=500,
            min_cash_balance=500,
            tax_rate=0.21,
        )

        # Build and solve model
        model = MacBookFinancialModel(params)
        model.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)
        result = model.solve(verbose=False)

        assert result is not None

        # Get results
        results = model.get_results()
        assert results['status'] == 'optimal'

        # Create visualizations
        prod_chart, sales_chart = create_production_sales_charts(
            results, params.product_names
        )
        income_chart = create_income_statement_chart(results)
        balance_chart = create_balance_sheet_chart(results)
        cashflow_chart = create_cashflow_chart(results)
        kpis = calculate_macbook_kpis(results)

        # Verify all visualizations created
        assert prod_chart is not None
        assert sales_chart is not None
        assert income_chart is not None
        assert balance_chart is not None
        assert cashflow_chart is not None
        assert len(kpis) > 0

    def test_workforce_workflow_end_to_end(self):
        """Test complete Workforce model workflow"""
        # Create parameters
        params = HRParameters(
            quarterly_hr_budget=1500,
            max_hires_per_quarter=800,
        )

        # Build and solve model
        model = WorkforcePlanningModel(params)
        model.set_objective(HRObjectiveType.BALANCED_SCORECARD)
        model.set_engineering_ratio(min_ratio=0.40)

        result = model.solve(verbose=False)
        assert result is not None

        # Get results
        results = model.get_results()
        assert results['status'] == 'optimal'

        # Create visualizations
        hc_div_chart = create_headcount_by_division_chart(
            results, params.division_names
        )
        hc_level_chart = create_headcount_by_level_chart(
            results, params.level_names
        )
        hiring_chart = create_hiring_plan_chart(results)
        cost_chart = create_hr_cost_chart(results)
        prod_chart = create_productivity_chart(results)
        kpis = calculate_workforce_kpis(results, params.opening_headcount)

        # Verify all visualizations created
        assert hc_div_chart is not None
        assert hc_level_chart is not None
        assert hiring_chart is not None
        assert cost_chart is not None
        assert prod_chart is not None
        assert len(kpis) > 0

    def test_parameter_changes_affect_results(self):
        """Test that changing parameters affects optimization results"""
        # Test with low costs
        model1 = MacBookFinancialModel(
            MacBookParameters(fixed_operating_costs=600, rd_costs=400)
        )
        model1.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)
        model1.solve(verbose=False)
        results1 = model1.get_results()

        # Test with high costs
        model2 = MacBookFinancialModel(
            MacBookParameters(fixed_operating_costs=1000, rd_costs=700)
        )
        model2.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)
        model2.solve(verbose=False)
        results2 = model2.get_results()

        # Net income should be higher with lower costs
        ni1 = np.sum(results1['net_income'])
        ni2 = np.sum(results2['net_income'])

        assert ni1 > ni2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
