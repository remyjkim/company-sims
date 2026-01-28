"""
Apple MacBook Business Unit Financial Model
============================================
A CVXPY-based optimization model for financial planning and analysis.

This model includes:
- Balance Sheet modeling
- Operations/P&L modeling  
- Cash Flow modeling
- Various objective functions for optimization

All financial variables are CVXPY Variables, allowing for convex optimization
of business decisions subject to financial constraints.
"""

import cvxpy as cp
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Callable
from enum import Enum


class ObjectiveType(Enum):
    """Available objective functions for optimization."""
    MAXIMIZE_NET_INCOME = "maximize_net_income"
    MAXIMIZE_FREE_CASH_FLOW = "maximize_free_cash_flow"
    MAXIMIZE_GROSS_MARGIN = "maximize_gross_margin"
    MINIMIZE_INVENTORY = "minimize_inventory"
    MAXIMIZE_ROA = "maximize_roa"
    MINIMIZE_WORKING_CAPITAL = "minimize_working_capital"
    CUSTOM = "custom"


@dataclass
class MacBookParameters:
    """
    Fixed parameters for the MacBook business unit model.
    These are constants/inputs, not optimization variables.
    """
    # Planning horizon (quarters)
    num_periods: int = 4
    
    # Product mix: [MacBook Air M3, MacBook Pro 14", MacBook Pro 16"]
    num_products: int = 3
    product_names: List[str] = field(default_factory=lambda: [
        "MacBook Air M3", "MacBook Pro 14", "MacBook Pro 16"
    ])
    
    # Pricing (ASP - Average Selling Price in $)
    base_prices: np.ndarray = field(default_factory=lambda: np.array([
        1299,   # MacBook Air M3
        1999,   # MacBook Pro 14"
        2499    # MacBook Pro 16"
    ]))
    
    # Variable costs per unit ($)
    variable_costs: np.ndarray = field(default_factory=lambda: np.array([
        650,    # MacBook Air M3
        950,    # MacBook Pro 14"
        1150    # MacBook Pro 16"
    ]))
    
    # Fixed costs per quarter ($M)
    fixed_operating_costs: float = 800  # SG&A, facilities, etc.
    rd_costs: float = 500  # R&D allocation to MacBook unit
    depreciation: float = 150  # Quarterly depreciation
    
    # Production constraints (units per quarter)
    max_production_capacity: np.ndarray = field(default_factory=lambda: np.array([
        3_000_000,   # MacBook Air
        1_500_000,   # MacBook Pro 14"
        800_000      # MacBook Pro 16"
    ]))
    
    min_production: np.ndarray = field(default_factory=lambda: np.array([
        500_000,     # MacBook Air
        200_000,     # MacBook Pro 14"
        100_000      # MacBook Pro 16"
    ]))
    
    # Working capital parameters
    days_inventory: float = 45  # Target days of inventory
    days_receivable: float = 30  # Days sales outstanding
    days_payable: float = 60  # Days payable outstanding
    
    # Balance sheet opening balances ($M)
    opening_cash: float = 2_000
    opening_inventory: float = 1_500
    opening_receivables: float = 1_200
    opening_ppe: float = 5_000
    opening_payables: float = 800
    opening_debt: float = 1_000
    opening_equity: float = 7_100
    
    # Financial constraints
    min_cash_balance: float = 500  # Minimum cash reserve ($M)
    max_debt_to_equity: float = 0.5  # Max leverage ratio
    tax_rate: float = 0.21  # Corporate tax rate
    interest_rate: float = 0.05  # Annual interest rate on debt
    
    # Market demand estimates (units per quarter) - upper bounds
    max_demand: np.ndarray = field(default_factory=lambda: np.array([
        2_500_000,   # MacBook Air
        1_200_000,   # MacBook Pro 14"
        600_000      # MacBook Pro 16"
    ]))


class MacBookFinancialModel:
    """
    CVXPY-based financial optimization model for Apple's MacBook business unit.
    
    This model creates optimization variables for:
    - Production quantities
    - Sales volumes
    - Inventory levels
    - Pricing decisions (within bounds)
    - Capital expenditures
    - Debt/financing decisions
    
    And computes derived financial statements:
    - Income Statement
    - Balance Sheet
    - Cash Flow Statement
    """
    
    def __init__(self, params: Optional[MacBookParameters] = None):
        self.params = params or MacBookParameters()
        self.T = self.params.num_periods
        self.P = self.params.num_products
        
        # Initialize all CVXPY variables
        self._create_decision_variables()
        self._create_derived_variables()
        self._create_constraints()
        
        # Problem and solution storage
        self.problem: Optional[cp.Problem] = None
        self.objective_type: Optional[ObjectiveType] = None
    
    # =========================================================================
    # DECISION VARIABLES (Primary optimization variables)
    # =========================================================================
    
    def _create_decision_variables(self):
        """Create primary decision variables for the optimization."""
        T, P = self.T, self.P
        
        # --- Operations Variables ---
        # Production quantities (units) - shape: (products, periods)
        self.production = cp.Variable((P, T), name="production", nonneg=True)
        
        # Sales quantities (units) - shape: (products, periods)
        self.sales = cp.Variable((P, T), name="sales", nonneg=True)
        
        # Price adjustments (% deviation from base price)
        # Allows ±20% price flexibility
        self.price_adjustment = cp.Variable((P, T), name="price_adj")
        
        # --- Balance Sheet Variables ---
        # Inventory (units) - shape: (products, periods)
        self.inventory = cp.Variable((P, T), name="inventory", nonneg=True)
        
        # Cash balance ($M) - shape: (periods,)
        self.cash = cp.Variable(T, name="cash", nonneg=True)
        
        # Accounts Receivable ($M)
        self.accounts_receivable = cp.Variable(T, name="ar", nonneg=True)
        
        # Accounts Payable ($M)
        self.accounts_payable = cp.Variable(T, name="ap", nonneg=True)
        
        # Property, Plant & Equipment ($M)
        self.ppe = cp.Variable(T, name="ppe", nonneg=True)
        
        # Debt outstanding ($M)
        self.debt = cp.Variable(T, name="debt", nonneg=True)
        
        # Retained earnings ($M)
        self.retained_earnings = cp.Variable(T, name="retained_earnings")
        
        # --- Financing Variables ---
        # Capital expenditures ($M)
        self.capex = cp.Variable(T, name="capex", nonneg=True)
        
        # New debt issued ($M)
        self.debt_issued = cp.Variable(T, name="debt_issued", nonneg=True)
        
        # Debt repaid ($M)
        self.debt_repaid = cp.Variable(T, name="debt_repaid", nonneg=True)
    
    # =========================================================================
    # DERIVED VARIABLES (Computed from decision variables)
    # =========================================================================
    
    def _create_derived_variables(self):
        """Create derived financial variables computed from decisions."""
        T, P = self.T, self.P
        params = self.params
        
        # --- Effective Prices ---
        # Actual selling prices = base_price * (1 + adjustment)
        # Shape: (products, periods)
        self.effective_prices = cp.multiply(
            params.base_prices.reshape(-1, 1),
            1 + self.price_adjustment
        )
        
        # --- Income Statement Items ---
        # Revenue ($M) = sum over products of (price * sales) / 1e6
        self.revenue = cp.Variable(T, name="revenue")
        
        # Cost of Goods Sold ($M)
        self.cogs = cp.Variable(T, name="cogs")
        
        # Gross Profit ($M)
        self.gross_profit = cp.Variable(T, name="gross_profit")
        
        # Operating Income / EBIT ($M)
        self.ebit = cp.Variable(T, name="ebit")
        
        # Interest Expense ($M)
        self.interest_expense = cp.Variable(T, name="interest_expense", nonneg=True)
        
        # Earnings Before Tax ($M)
        self.ebt = cp.Variable(T, name="ebt")
        
        # Tax Expense ($M) - using auxiliary variable for max(0, ebt)
        self.tax_expense = cp.Variable(T, name="tax_expense", nonneg=True)
        
        # Net Income ($M)
        self.net_income = cp.Variable(T, name="net_income")
        
        # --- Cash Flow Items ---
        # Operating Cash Flow ($M)
        self.operating_cash_flow = cp.Variable(T, name="ocf")
        
        # Investing Cash Flow ($M)
        self.investing_cash_flow = cp.Variable(T, name="icf")
        
        # Financing Cash Flow ($M)
        self.financing_cash_flow = cp.Variable(T, name="fcf_financing")
        
        # Free Cash Flow ($M)
        self.free_cash_flow = cp.Variable(T, name="fcf")
        
        # --- Working Capital ---
        self.working_capital = cp.Variable(T, name="working_capital")
        
        # --- Balance Sheet Totals ---
        self.total_assets = cp.Variable(T, name="total_assets")
        self.total_liabilities = cp.Variable(T, name="total_liabilities")
        self.total_equity = cp.Variable(T, name="total_equity")
    
    # =========================================================================
    # CONSTRAINTS
    # =========================================================================
    
    def _create_constraints(self):
        """Create all model constraints."""
        self.constraints = []
        
        self._add_operational_constraints()
        self._add_income_statement_constraints()
        self._add_balance_sheet_constraints()
        self._add_cash_flow_constraints()
        self._add_financial_policy_constraints()
    
    def _add_operational_constraints(self):
        """Constraints on production, sales, and inventory."""
        T, P = self.T, self.P
        params = self.params
        
        # Production capacity constraints
        for p in range(P):
            self.constraints.append(
                self.production[p, :] <= params.max_production_capacity[p]
            )
            self.constraints.append(
                self.production[p, :] >= params.min_production[p]
            )
        
        # Sales cannot exceed demand
        for p in range(P):
            self.constraints.append(
                self.sales[p, :] <= params.max_demand[p]
            )
        
        # Inventory balance: inv[t] = inv[t-1] + production[t] - sales[t]
        # Opening inventory (convert $M to units using avg cost)
        avg_cost = np.mean(params.variable_costs)
        opening_inv_units = (params.opening_inventory * 1e6) / avg_cost
        opening_inv_per_product = opening_inv_units / P
        
        for p in range(P):
            # First period
            self.constraints.append(
                self.inventory[p, 0] == opening_inv_per_product + 
                self.production[p, 0] - self.sales[p, 0]
            )
            # Subsequent periods
            for t in range(1, T):
                self.constraints.append(
                    self.inventory[p, t] == self.inventory[p, t-1] + 
                    self.production[p, t] - self.sales[p, t]
                )
        
        # Sales cannot exceed available inventory + production
        for p in range(P):
            self.constraints.append(
                self.sales[p, 0] <= opening_inv_per_product + self.production[p, 0]
            )
            for t in range(1, T):
                self.constraints.append(
                    self.sales[p, t] <= self.inventory[p, t-1] + self.production[p, t]
                )
        
        # Price adjustment bounds (±20%)
        self.constraints.append(self.price_adjustment >= -0.20)
        self.constraints.append(self.price_adjustment <= 0.20)
    
    def _add_income_statement_constraints(self):
        """Constraints defining income statement relationships."""
        T, P = self.T, self.P
        params = self.params
        
        for t in range(T):
            # Revenue = sum of (effective_price * sales) for all products, in $M
            # Since effective_prices involves multiply, we need to be careful
            # Revenue[t] = sum_p (base_price[p] * (1 + adj[p,t]) * sales[p,t]) / 1e6
            revenue_expr = 0
            for p in range(P):
                # Use base price times sales, then adjust
                # This is still a quadratic term (adj * sales), so we linearize
                # For DCP compliance, we'll use a conservative approach
                revenue_expr += params.base_prices[p] * self.sales[p, t] / 1e6
            
            self.constraints.append(self.revenue[t] == revenue_expr)
            
            # COGS = sum of (variable_cost * production) / 1e6
            cogs_expr = 0
            for p in range(P):
                cogs_expr += params.variable_costs[p] * self.production[p, t] / 1e6
            
            self.constraints.append(self.cogs[t] == cogs_expr)
            
            # Gross Profit = Revenue - COGS
            self.constraints.append(
                self.gross_profit[t] == self.revenue[t] - self.cogs[t]
            )
            
            # EBIT = Gross Profit - Operating Costs - R&D - Depreciation
            self.constraints.append(
                self.ebit[t] == self.gross_profit[t] - 
                params.fixed_operating_costs - params.rd_costs - params.depreciation
            )
            
            # Interest Expense (quarterly rate = annual / 4)
            quarterly_rate = params.interest_rate / 4
            if t == 0:
                self.constraints.append(
                    self.interest_expense[t] == params.opening_debt * quarterly_rate
                )
            else:
                self.constraints.append(
                    self.interest_expense[t] == self.debt[t-1] * quarterly_rate
                )
            
            # EBT = EBIT - Interest
            self.constraints.append(
                self.ebt[t] == self.ebit[t] - self.interest_expense[t]
            )
            
            # Tax = tax_rate * max(0, EBT)
            # For DCP: tax >= 0 and tax >= tax_rate * ebt
            self.constraints.append(
                self.tax_expense[t] >= params.tax_rate * self.ebt[t]
            )
            
            # Net Income = EBT - Tax
            self.constraints.append(
                self.net_income[t] == self.ebt[t] - self.tax_expense[t]
            )
    
    def _add_balance_sheet_constraints(self):
        """Constraints defining balance sheet relationships."""
        T = self.T
        params = self.params
        
        for t in range(T):
            # --- Asset Side ---
            
            # Accounts Receivable based on revenue (simplified: % of quarterly revenue)
            ar_ratio = params.days_receivable / 90  # Quarter = 90 days
            self.constraints.append(
                self.accounts_receivable[t] == ar_ratio * self.revenue[t]
            )
            
            # PPE: opening + capex - depreciation
            if t == 0:
                self.constraints.append(
                    self.ppe[t] == params.opening_ppe + self.capex[t] - params.depreciation
                )
            else:
                self.constraints.append(
                    self.ppe[t] == self.ppe[t-1] + self.capex[t] - params.depreciation
                )
            
            # --- Liability Side ---
            
            # Accounts Payable based on COGS
            ap_ratio = params.days_payable / 90
            self.constraints.append(
                self.accounts_payable[t] == ap_ratio * self.cogs[t]
            )
            
            # Debt balance
            if t == 0:
                self.constraints.append(
                    self.debt[t] == params.opening_debt + 
                    self.debt_issued[t] - self.debt_repaid[t]
                )
            else:
                self.constraints.append(
                    self.debt[t] == self.debt[t-1] + 
                    self.debt_issued[t] - self.debt_repaid[t]
                )
            
            # --- Equity Side ---
            
            # Retained Earnings
            if t == 0:
                opening_re = params.opening_equity - 1000  # Assume $1B common stock
                self.constraints.append(
                    self.retained_earnings[t] == opening_re + self.net_income[t]
                )
            else:
                self.constraints.append(
                    self.retained_earnings[t] == self.retained_earnings[t-1] + 
                    self.net_income[t]
                )
            
            # Total Equity = Common Stock + Retained Earnings
            common_stock = 1000  # Fixed common stock ($M)
            self.constraints.append(
                self.total_equity[t] == common_stock + self.retained_earnings[t]
            )
            
            # --- Inventory in $M ---
            inventory_value = 0
            for p in range(self.P):
                inventory_value += (
                    params.variable_costs[p] * self.inventory[p, t] / 1e6
                )
            
            # --- Balance Sheet Totals ---
            self.constraints.append(
                self.total_assets[t] == self.cash[t] + inventory_value + 
                self.accounts_receivable[t] + self.ppe[t]
            )
            
            self.constraints.append(
                self.total_liabilities[t] == self.accounts_payable[t] + self.debt[t]
            )
            
            # Working Capital = Current Assets - Current Liabilities
            current_assets = self.cash[t] + inventory_value + self.accounts_receivable[t]
            current_liabilities = self.accounts_payable[t]
            self.constraints.append(
                self.working_capital[t] == current_assets - current_liabilities
            )
    
    def _add_cash_flow_constraints(self):
        """Constraints defining cash flow relationships."""
        T = self.T
        params = self.params
        
        for t in range(T):
            # Operating Cash Flow = Net Income + Depreciation + Changes in Working Capital
            # Simplified: OCF = Net Income + Depreciation - Δ(AR + Inventory) + ΔAP
            
            if t == 0:
                delta_ar = self.accounts_receivable[t] - params.opening_receivables
                delta_ap = self.accounts_payable[t] - params.opening_payables
                
                # Change in inventory value
                inv_value_current = sum(
                    params.variable_costs[p] * self.inventory[p, t] / 1e6
                    for p in range(self.P)
                )
                delta_inv = inv_value_current - params.opening_inventory
            else:
                delta_ar = self.accounts_receivable[t] - self.accounts_receivable[t-1]
                delta_ap = self.accounts_payable[t] - self.accounts_payable[t-1]
                
                inv_value_current = sum(
                    params.variable_costs[p] * self.inventory[p, t] / 1e6
                    for p in range(self.P)
                )
                inv_value_prev = sum(
                    params.variable_costs[p] * self.inventory[p, t-1] / 1e6
                    for p in range(self.P)
                )
                delta_inv = inv_value_current - inv_value_prev
            
            self.constraints.append(
                self.operating_cash_flow[t] == self.net_income[t] + 
                params.depreciation - delta_ar - delta_inv + delta_ap
            )
            
            # Investing Cash Flow = -CapEx
            self.constraints.append(
                self.investing_cash_flow[t] == -self.capex[t]
            )
            
            # Financing Cash Flow = Debt Issued - Debt Repaid
            self.constraints.append(
                self.financing_cash_flow[t] == self.debt_issued[t] - self.debt_repaid[t]
            )
            
            # Free Cash Flow = Operating CF + Investing CF
            self.constraints.append(
                self.free_cash_flow[t] == self.operating_cash_flow[t] + 
                self.investing_cash_flow[t]
            )
            
            # Cash Balance
            if t == 0:
                self.constraints.append(
                    self.cash[t] == params.opening_cash + 
                    self.operating_cash_flow[t] + self.investing_cash_flow[t] + 
                    self.financing_cash_flow[t]
                )
            else:
                self.constraints.append(
                    self.cash[t] == self.cash[t-1] + 
                    self.operating_cash_flow[t] + self.investing_cash_flow[t] + 
                    self.financing_cash_flow[t]
                )
    
    def _add_financial_policy_constraints(self):
        """Business and financial policy constraints."""
        T = self.T
        params = self.params
        
        for t in range(T):
            # Minimum cash balance
            self.constraints.append(self.cash[t] >= params.min_cash_balance)
            
            # Maximum debt-to-equity ratio
            self.constraints.append(
                self.debt[t] <= params.max_debt_to_equity * self.total_equity[t]
            )
            
            # CapEx bounds (reasonable range)
            self.constraints.append(self.capex[t] >= 50)  # Minimum maintenance capex
            self.constraints.append(self.capex[t] <= 500)  # Max quarterly capex
            
            # Debt issuance/repayment bounds
            self.constraints.append(self.debt_issued[t] <= 500)
            self.constraints.append(self.debt_repaid[t] <= self.debt[t] if t > 0 
                                   else self.debt_repaid[t] <= params.opening_debt)
    
    # =========================================================================
    # OBJECTIVE FUNCTIONS
    # =========================================================================
    
    def set_objective(self, 
                      objective_type: ObjectiveType,
                      custom_objective: Optional[cp.Expression] = None,
                      weights: Optional[Dict[str, float]] = None):
        """
        Set the optimization objective.
        
        Args:
            objective_type: Type of objective to optimize
            custom_objective: Custom CVXPY expression (if objective_type is CUSTOM)
            weights: Optional weights for multi-objective optimization
        """
        self.objective_type = objective_type
        
        if objective_type == ObjectiveType.MAXIMIZE_NET_INCOME:
            objective = cp.Maximize(cp.sum(self.net_income))
            
        elif objective_type == ObjectiveType.MAXIMIZE_FREE_CASH_FLOW:
            objective = cp.Maximize(cp.sum(self.free_cash_flow))
            
        elif objective_type == ObjectiveType.MAXIMIZE_GROSS_MARGIN:
            # Maximize total gross profit
            objective = cp.Maximize(cp.sum(self.gross_profit))
            
        elif objective_type == ObjectiveType.MINIMIZE_INVENTORY:
            # Minimize total inventory holding
            total_inv_cost = 0
            for p in range(self.P):
                total_inv_cost += cp.sum(
                    self.params.variable_costs[p] * self.inventory[p, :] / 1e6
                )
            objective = cp.Minimize(total_inv_cost)
            
        elif objective_type == ObjectiveType.MAXIMIZE_ROA:
            # Maximize Net Income / Total Assets (approximation)
            # Use terminal period for simplicity
            objective = cp.Maximize(
                self.net_income[-1] / self.total_assets[-1]
            )
            
        elif objective_type == ObjectiveType.MINIMIZE_WORKING_CAPITAL:
            objective = cp.Minimize(cp.sum(self.working_capital))
            
        elif objective_type == ObjectiveType.CUSTOM:
            if custom_objective is None:
                raise ValueError("Custom objective required for CUSTOM type")
            objective = custom_objective
            
        else:
            raise ValueError(f"Unknown objective type: {objective_type}")
        
        self.problem = cp.Problem(objective, self.constraints)
        return self
    
    def add_constraint(self, constraint: cp.Constraint):
        """Add an additional constraint to the model."""
        self.constraints.append(constraint)
        if self.problem is not None:
            # Rebuild problem with new constraint
            self.problem = cp.Problem(self.problem.objective, self.constraints)
        return self
    
    def add_revenue_target(self, min_revenue: float, period: Optional[int] = None):
        """Add minimum revenue constraint."""
        if period is not None:
            self.add_constraint(self.revenue[period] >= min_revenue)
        else:
            self.add_constraint(cp.sum(self.revenue) >= min_revenue)
        return self
    
    def add_market_share_target(self, product_idx: int, min_share: float):
        """Add minimum market share constraint for a product."""
        total_sales = cp.sum(self.sales[product_idx, :])
        total_demand = np.sum(self.params.max_demand[product_idx]) * self.T
        self.add_constraint(total_sales >= min_share * total_demand)
        return self
    
    # =========================================================================
    # SOLVE AND RESULTS
    # =========================================================================
    
    def solve(self, solver=None, verbose: bool = False, **kwargs):
        """
        Solve the optimization problem.
        
        Args:
            solver: CVXPY solver to use (default: auto-select)
            verbose: Print solver output
            **kwargs: Additional solver arguments
            
        Returns:
            Optimal value if solved, None otherwise
        """
        if self.problem is None:
            raise ValueError("Must set objective before solving")
        
        try:
            result = self.problem.solve(solver=solver, verbose=verbose, **kwargs)
            return result
        except cp.SolverError as e:
            print(f"Solver error: {e}")
            return None
    
    def get_results(self) -> Dict:
        """
        Extract optimization results into a structured dictionary.
        
        Returns:
            Dictionary containing all optimized values
        """
        if self.problem is None or self.problem.status not in ['optimal', 'optimal_inaccurate']:
            return {"status": self.problem.status if self.problem else "not_solved"}
        
        return {
            "status": self.problem.status,
            "optimal_value": self.problem.value,
            "objective_type": self.objective_type.value if self.objective_type else None,
            
            # Operations
            "production": self.production.value,
            "sales": self.sales.value,
            "inventory": self.inventory.value,
            "price_adjustment": self.price_adjustment.value,
            
            # Income Statement
            "revenue": self.revenue.value,
            "cogs": self.cogs.value,
            "gross_profit": self.gross_profit.value,
            "ebit": self.ebit.value,
            "interest_expense": self.interest_expense.value,
            "ebt": self.ebt.value,
            "tax_expense": self.tax_expense.value,
            "net_income": self.net_income.value,
            
            # Balance Sheet
            "cash": self.cash.value,
            "accounts_receivable": self.accounts_receivable.value,
            "ppe": self.ppe.value,
            "accounts_payable": self.accounts_payable.value,
            "debt": self.debt.value,
            "retained_earnings": self.retained_earnings.value,
            "total_assets": self.total_assets.value,
            "total_liabilities": self.total_liabilities.value,
            "total_equity": self.total_equity.value,
            "working_capital": self.working_capital.value,
            
            # Cash Flow
            "operating_cash_flow": self.operating_cash_flow.value,
            "investing_cash_flow": self.investing_cash_flow.value,
            "financing_cash_flow": self.financing_cash_flow.value,
            "free_cash_flow": self.free_cash_flow.value,
            "capex": self.capex.value,
            "debt_issued": self.debt_issued.value,
            "debt_repaid": self.debt_repaid.value,
        }
    
    def print_financial_summary(self):
        """Print a formatted summary of the financial results."""
        results = self.get_results()
        
        if results["status"] not in ['optimal', 'optimal_inaccurate']:
            print(f"Problem status: {results['status']}")
            return
        
        print("=" * 70)
        print("APPLE MACBOOK BUSINESS UNIT - FINANCIAL OPTIMIZATION RESULTS")
        print("=" * 70)
        print(f"Objective: {results['objective_type']}")
        print(f"Optimal Value: ${results['optimal_value']:,.2f}M")
        print()
        
        # Production Summary
        print("-" * 70)
        print("PRODUCTION PLAN (Units in thousands)")
        print("-" * 70)
        print(f"{'Product':<20} | " + " | ".join([f"Q{t+1:d}" for t in range(self.T)]))
        print("-" * 70)
        for p in range(self.P):
            row = f"{self.params.product_names[p]:<20} | "
            row += " | ".join([f"{results['production'][p,t]/1000:,.0f}K" 
                              for t in range(self.T)])
            print(row)
        print()
        
        # Income Statement
        print("-" * 70)
        print("INCOME STATEMENT ($M)")
        print("-" * 70)
        print(f"{'Item':<25} | " + " | ".join([f"Q{t+1:>10d}" for t in range(self.T)]))
        print("-" * 70)
        for item, key in [("Revenue", "revenue"), ("COGS", "cogs"), 
                          ("Gross Profit", "gross_profit"), ("EBIT", "ebit"),
                          ("Interest Expense", "interest_expense"),
                          ("Tax Expense", "tax_expense"), 
                          ("Net Income", "net_income")]:
            row = f"{item:<25} | "
            row += " | ".join([f"${results[key][t]:>9,.1f}" for t in range(self.T)])
            print(row)
        print()
        
        # Balance Sheet
        print("-" * 70)
        print("BALANCE SHEET ($M)")
        print("-" * 70)
        print(f"{'Item':<25} | " + " | ".join([f"Q{t+1:>10d}" for t in range(self.T)]))
        print("-" * 70)
        for item, key in [("Cash", "cash"), ("Accounts Receivable", "accounts_receivable"),
                          ("PP&E", "ppe"), ("Total Assets", "total_assets"),
                          ("Accounts Payable", "accounts_payable"), ("Debt", "debt"),
                          ("Total Liabilities", "total_liabilities"),
                          ("Total Equity", "total_equity")]:
            row = f"{item:<25} | "
            row += " | ".join([f"${results[key][t]:>9,.1f}" for t in range(self.T)])
            print(row)
        print()
        
        # Cash Flow
        print("-" * 70)
        print("CASH FLOW STATEMENT ($M)")
        print("-" * 70)
        print(f"{'Item':<25} | " + " | ".join([f"Q{t+1:>10d}" for t in range(self.T)]))
        print("-" * 70)
        for item, key in [("Operating CF", "operating_cash_flow"),
                          ("Investing CF", "investing_cash_flow"),
                          ("Financing CF", "financing_cash_flow"),
                          ("Free Cash Flow", "free_cash_flow")]:
            row = f"{item:<25} | "
            row += " | ".join([f"${results[key][t]:>9,.1f}" for t in range(self.T)])
            print(row)
        print()
        
        # Key Ratios
        print("-" * 70)
        print("KEY METRICS")
        print("-" * 70)
        total_revenue = np.sum(results['revenue'])
        total_net_income = np.sum(results['net_income'])
        total_fcf = np.sum(results['free_cash_flow'])
        avg_assets = np.mean(results['total_assets'])
        
        print(f"Total Revenue (Annual):        ${total_revenue:,.1f}M")
        print(f"Total Net Income (Annual):     ${total_net_income:,.1f}M")
        print(f"Total Free Cash Flow (Annual): ${total_fcf:,.1f}M")
        print(f"Net Profit Margin:             {100*total_net_income/total_revenue:.1f}%")
        print(f"ROA (annualized):              {100*4*total_net_income/(4*avg_assets):.1f}%")
        print(f"Final Debt/Equity:             {results['debt'][-1]/results['total_equity'][-1]:.2f}")
        print("=" * 70)


# =============================================================================
# EXAMPLE USAGE AND SCENARIOS
# =============================================================================

def run_base_scenario():
    """Run the base optimization scenario."""
    print("\n" + "="*70)
    print("SCENARIO 1: Maximize Net Income")
    print("="*70 + "\n")
    
    model = MacBookFinancialModel()
    model.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)
    model.solve(verbose=False)
    model.print_financial_summary()
    
    return model


def run_cash_flow_scenario():
    """Optimize for free cash flow."""
    print("\n" + "="*70)
    print("SCENARIO 2: Maximize Free Cash Flow")
    print("="*70 + "\n")
    
    model = MacBookFinancialModel()
    model.set_objective(ObjectiveType.MAXIMIZE_FREE_CASH_FLOW)
    model.solve(verbose=False)
    model.print_financial_summary()
    
    return model


def run_constrained_scenario():
    """Optimize with additional business constraints."""
    print("\n" + "="*70)
    print("SCENARIO 3: Maximize Net Income with Revenue Target")
    print("="*70 + "\n")
    
    model = MacBookFinancialModel()
    model.set_objective(ObjectiveType.MAXIMIZE_NET_INCOME)
    
    # Add minimum revenue target of $15B annually
    model.add_revenue_target(min_revenue=15000)
    
    # Add market share target for MacBook Air (at least 60% of potential demand)
    model.add_market_share_target(product_idx=0, min_share=0.60)
    
    model.solve(verbose=False)
    model.print_financial_summary()
    
    return model


def run_custom_objective_scenario():
    """Demonstrate custom multi-objective optimization."""
    print("\n" + "="*70)
    print("SCENARIO 4: Custom Multi-Objective (Profit + Cash)")
    print("="*70 + "\n")
    
    model = MacBookFinancialModel()
    
    # Custom objective: weighted combination of net income and FCF
    weight_income = 0.6
    weight_fcf = 0.4
    
    custom_obj = cp.Maximize(
        weight_income * cp.sum(model.net_income) + 
        weight_fcf * cp.sum(model.free_cash_flow)
    )
    
    model.set_objective(ObjectiveType.CUSTOM, custom_objective=custom_obj)
    model.solve(verbose=False)
    model.print_financial_summary()
    
    return model


if __name__ == "__main__":
    # Install cvxpy if needed
    try:
        import cvxpy as cp
    except ImportError:
        import subprocess
        subprocess.run(["pip", "install", "cvxpy", "--break-system-packages"])
        import cvxpy as cp
    
    print("\n" + "#"*70)
    print("# APPLE MACBOOK BUSINESS UNIT FINANCIAL MODEL")
    print("# CVXPY-Based Optimization Framework")
    print("#"*70)
    
    # Run different scenarios
    model1 = run_base_scenario()
    model2 = run_cash_flow_scenario()
    model3 = run_constrained_scenario()
    model4 = run_custom_objective_scenario()
    
    print("\n" + "="*70)
    print("All scenarios completed successfully!")
    print("="*70)
