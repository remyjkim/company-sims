"""
Human Resources / Workforce Planning Optimization Model
========================================================
A CVXPY-based optimization model for workforce planning and resource allocation.

This model includes:
- Headcount planning by division and level
- Hiring and attrition modeling
- Compensation and total cost modeling
- Productivity and output modeling
- Skills/capability constraints
- Budget and financial integration

All variables are CVXPY Variables, formulated as a convex optimization problem.
"""

import cvxpy as cp
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from enum import Enum


class HRObjectiveType(Enum):
    """Available objective functions for HR optimization."""
    MINIMIZE_TOTAL_COST = "minimize_total_cost"
    MAXIMIZE_PRODUCTIVITY = "maximize_productivity"
    MAXIMIZE_OUTPUT = "maximize_output"
    MINIMIZE_ATTRITION_RISK = "minimize_attrition_risk"
    MAXIMIZE_CAPACITY = "maximize_capacity"
    BALANCED_SCORECARD = "balanced_scorecard"
    CUSTOM = "custom"


@dataclass
class HRParameters:
    """
    Fixed parameters for the workforce planning model.
    Modeled after a large tech company structure.
    """
    # Planning horizon (quarters)
    num_periods: int = 4
    
    # Divisions
    num_divisions: int = 6
    division_names: List[str] = field(default_factory=lambda: [
        "Engineering",
        "Product & Design", 
        "Sales & Marketing",
        "Operations",
        "G&A (Finance/HR/Legal)",
        "Customer Support"
    ])
    
    # Levels (7 levels from Junior to Executive)
    num_levels: int = 7
    level_names: List[str] = field(default_factory=lambda: [
        "Junior (IC1-2)", "Mid (IC3-4)", "Senior (IC5-6)", "Staff (IC7+)",
        "Manager", "Director", "Executive"
    ])
    
    # Base compensation by level (annual, $K)
    base_salary: np.ndarray = field(default_factory=lambda: np.array([
        120, 180, 250, 350, 280, 400, 600
    ]))
    
    # Benefits & overhead multiplier
    burden_rate: float = 1.35
    
    # Equity compensation as % of base salary by level
    equity_percent: np.ndarray = field(default_factory=lambda: np.array([
        0.15, 0.25, 0.40, 0.60, 0.50, 0.80, 1.50
    ]))
    
    # Productivity indices by division
    division_productivity: np.ndarray = field(default_factory=lambda: np.array([
        1.0,   # Engineering
        0.8,   # Product & Design
        1.5,   # Sales & Marketing
        0.6,   # Operations
        0.3,   # G&A
        0.4    # Customer Support
    ]))
    
    # Productivity multiplier by level
    level_productivity: np.ndarray = field(default_factory=lambda: np.array([
        0.5, 1.0, 1.8, 2.5, 1.5, 2.0, 3.0
    ]))
    
    # Natural attrition rates by level (quarterly)
    base_attrition_rate: np.ndarray = field(default_factory=lambda: np.array([
        0.06, 0.05, 0.04, 0.03, 0.04, 0.03, 0.02
    ]))
    
    # Hiring costs per level ($K)
    hiring_cost: np.ndarray = field(default_factory=lambda: np.array([
        25, 40, 60, 80, 70, 100, 150
    ]))
    
    # Time to productivity (quarters) by level
    ramp_time: np.ndarray = field(default_factory=lambda: np.array([
        1.0, 1.5, 2.0, 2.5, 2.0, 2.5, 3.0
    ]))
    
    # Training budget per person per quarter ($K)
    training_budget_per_head: float = 2.0
    
    # Opening headcount by division x level
    opening_headcount: np.ndarray = field(default_factory=lambda: np.array([
        # Jun  Mid  Sen  Stf  Mgr  Dir  Exec
        [800, 1500, 1200, 400, 300, 80, 20],   # Engineering
        [100, 300, 250, 80, 60, 20, 8],        # Product & Design
        [200, 500, 400, 100, 150, 40, 12],     # Sales & Marketing
        [150, 400, 300, 50, 80, 25, 8],        # Operations
        [100, 250, 200, 40, 60, 20, 10],       # G&A
        [400, 600, 200, 30, 100, 15, 5],       # Customer Support
    ]))
    
    # Manager span of control
    min_span_of_control: float = 4.0
    max_span_of_control: float = 12.0
    
    # Director span
    min_director_span: float = 3.0
    max_director_span: float = 8.0
    
    # Minimum headcount by division
    min_headcount_by_division: np.ndarray = field(default_factory=lambda: np.array([
        3000, 600, 1000, 800, 500, 1000
    ]))
    
    # Maximum hiring capacity per quarter
    max_hires_per_quarter: int = 800
    
    # Budget constraint ($M per quarter)
    quarterly_hr_budget: float = 1500
    
    # Revenue model parameters
    revenue_per_productivity_unit: float = 0.5  # $M per productivity point
    
    # Minimum senior ratio by division
    min_senior_ratio: Dict[int, float] = field(default_factory=lambda: {
        0: 0.30, 1: 0.35, 2: 0.25, 3: 0.20, 4: 0.25, 5: 0.10
    })


class WorkforcePlanningModel:
    """
    CVXPY-based workforce planning and HR optimization model.
    
    Fully DCP-compliant formulation for convex optimization.
    """
    
    def __init__(self, params: Optional[HRParameters] = None):
        self.params = params or HRParameters()
        self.T = self.params.num_periods
        self.D = self.params.num_divisions
        self.L = self.params.num_levels
        
        self._create_decision_variables()
        self._create_derived_variables()
        self._create_constraints()
        
        self.problem: Optional[cp.Problem] = None
        self.objective_type: Optional[HRObjectiveType] = None
    
    # =========================================================================
    # DECISION VARIABLES
    # =========================================================================
    
    def _create_decision_variables(self):
        """Create primary decision variables."""
        T, D, L = self.T, self.D, self.L
        
        # Headcount by division, level, period: (D, L, T)
        self.headcount = cp.Variable((D, L, T), name="headcount", nonneg=True)
        
        # Hiring: (D, L, T)
        self.hires = cp.Variable((D, L, T), name="hires", nonneg=True)
        
        # Promotions from level l to l+1: (D, L-1, T)
        self.promotions = cp.Variable((D, L-1, T), name="promotions", nonneg=True)
        
        # Attrition (departures): (D, L, T)
        self.attrition = cp.Variable((D, L, T), name="attrition", nonneg=True)
        
        # Layoffs: (D, L, T)
        self.layoffs = cp.Variable((D, L, T), name="layoffs", nonneg=True)
        
        # Contractors by division: (D, T)
        self.contractors = cp.Variable((D, T), name="contractors", nonneg=True)
        
        # Retention bonus pool by division ($M): (D, T)
        self.retention_bonus = cp.Variable((D, T), name="retention_bonus", nonneg=True)
        
        # Training investment extra ($M): (D, T)
        self.training_extra = cp.Variable((D, T), name="training_extra", nonneg=True)
    
    # =========================================================================
    # DERIVED VARIABLES (Linear functions of decision variables)
    # =========================================================================
    
    def _create_derived_variables(self):
        """Create derived variables as linear expressions."""
        T, D, L = self.T, self.D, self.L
        
        # Headcount aggregates
        self.total_by_division = cp.Variable((D, T), name="total_by_div", nonneg=True)
        self.total_by_level = cp.Variable((L, T), name="total_by_level", nonneg=True)
        self.total_headcount = cp.Variable(T, name="total_hc", nonneg=True)
        self.total_fte = cp.Variable(T, name="total_fte", nonneg=True)
        
        # Cost variables
        self.salary_cost = cp.Variable((D, T), name="salary_cost", nonneg=True)
        self.equity_cost = cp.Variable((D, T), name="equity_cost", nonneg=True)
        self.total_comp = cp.Variable((D, T), name="total_comp", nonneg=True)
        self.total_hiring_cost = cp.Variable(T, name="hiring_cost", nonneg=True)
        self.training_cost = cp.Variable((D, T), name="training_cost", nonneg=True)
        self.contractor_cost = cp.Variable((D, T), name="contractor_cost", nonneg=True)
        self.total_hr_cost = cp.Variable(T, name="total_hr_cost", nonneg=True)
        self.severance_cost = cp.Variable(T, name="severance_cost", nonneg=True)
        
        # Productivity variables
        self.productivity_score = cp.Variable((D, T), name="productivity", nonneg=True)
        self.total_productivity = cp.Variable(T, name="total_prod", nonneg=True)
        self.effective_productivity = cp.Variable(T, name="eff_prod", nonneg=True)
        
        # Revenue
        self.revenue_contribution = cp.Variable(T, name="revenue", nonneg=True)
        
        # Risk metrics
        self.attrition_risk = cp.Variable(T, name="attrition_risk", nonneg=True)
    
    # =========================================================================
    # CONSTRAINTS
    # =========================================================================
    
    def _create_constraints(self):
        """Create all model constraints (DCP-compliant)."""
        self.constraints = []
        
        self._add_headcount_flow_constraints()
        self._add_organizational_structure_constraints()
        self._add_cost_constraints()
        self._add_productivity_constraints()
        self._add_capacity_constraints()
        self._add_policy_constraints()
    
    def _add_headcount_flow_constraints(self):
        """Conservation of headcount."""
        T, D, L = self.T, self.D, self.L
        params = self.params
        
        for d in range(D):
            for l in range(L):
                for t in range(T):
                    # Inflows
                    inflows = self.hires[d, l, t]
                    if l > 0:
                        inflows += self.promotions[d, l-1, t]
                    
                    # Outflows
                    outflows = self.attrition[d, l, t] + self.layoffs[d, l, t]
                    if l < L - 1:
                        outflows += self.promotions[d, l, t]
                    
                    # Flow balance
                    if t == 0:
                        self.constraints.append(
                            self.headcount[d, l, t] == params.opening_headcount[d, l] + 
                            inflows - outflows
                        )
                    else:
                        self.constraints.append(
                            self.headcount[d, l, t] == self.headcount[d, l, t-1] + 
                            inflows - outflows
                        )
        
        # Attrition bounds
        for d in range(D):
            for l in range(L):
                for t in range(T):
                    min_att = params.base_attrition_rate[l] * 0.5
                    max_att = params.base_attrition_rate[l] * 1.5
                    
                    if t == 0:
                        self.constraints.append(
                            self.attrition[d, l, t] >= min_att * params.opening_headcount[d, l]
                        )
                        self.constraints.append(
                            self.attrition[d, l, t] <= max_att * params.opening_headcount[d, l]
                        )
                    else:
                        self.constraints.append(
                            self.attrition[d, l, t] >= min_att * self.headcount[d, l, t-1]
                        )
                        self.constraints.append(
                            self.attrition[d, l, t] <= max_att * self.headcount[d, l, t-1]
                        )
        
        # Promotions limited by source level headcount
        for d in range(D):
            for l in range(L - 1):
                for t in range(T):
                    if t == 0:
                        self.constraints.append(
                            self.promotions[d, l, t] <= 0.10 * params.opening_headcount[d, l]
                        )
                    else:
                        self.constraints.append(
                            self.promotions[d, l, t] <= 0.10 * self.headcount[d, l, t-1]
                        )
        
        # Aggregate calculations
        for t in range(T):
            for d in range(D):
                self.constraints.append(
                    self.total_by_division[d, t] == cp.sum(self.headcount[d, :, t])
                )
            
            for l in range(L):
                self.constraints.append(
                    self.total_by_level[l, t] == cp.sum(self.headcount[:, l, t])
                )
            
            self.constraints.append(
                self.total_headcount[t] == cp.sum(self.headcount[:, :, t])
            )
            
            self.constraints.append(
                self.total_fte[t] == self.total_headcount[t] + cp.sum(self.contractors[:, t])
            )
    
    def _add_organizational_structure_constraints(self):
        """Org structure constraints (DCP-compliant)."""
        T, D, L = self.T, self.D, self.L
        params = self.params
        
        for d in range(D):
            for t in range(T):
                # IC levels (0-3)
                total_ics = cp.sum(self.headcount[d, 0:4, t])
                
                # Managers (level 4)
                managers = self.headcount[d, 4, t]
                
                # Directors (level 5)
                directors = self.headcount[d, 5, t]
                
                # Executives (level 6)
                executives = self.headcount[d, 6, t]
                
                # Manager span: 4-12 ICs per manager
                self.constraints.append(
                    total_ics >= params.min_span_of_control * managers
                )
                self.constraints.append(
                    total_ics <= params.max_span_of_control * managers
                )
                
                # Director span: 3-8 managers per director
                self.constraints.append(
                    managers >= params.min_director_span * directors
                )
                self.constraints.append(
                    managers <= params.max_director_span * directors
                )
                
                # Minimum executives
                self.constraints.append(executives >= 2)
                
                # Senior density: (senior + staff) >= min_ratio * total_ics
                senior_plus = self.headcount[d, 2, t] + self.headcount[d, 3, t]
                min_senior = params.min_senior_ratio.get(d, 0.2)
                self.constraints.append(senior_plus >= min_senior * total_ics)
        
        # Minimum headcount by division
        for d in range(D):
            for t in range(T):
                self.constraints.append(
                    self.total_by_division[d, t] >= params.min_headcount_by_division[d]
                )
    
    def _add_cost_constraints(self):
        """Cost calculations (DCP-compliant - all linear)."""
        T, D, L = self.T, self.D, self.L
        params = self.params
        
        for t in range(T):
            total_hiring = 0
            total_severance = 0
            
            for d in range(D):
                # Salary cost = sum of (headcount * salary * burden)
                salary_expr = 0
                equity_expr = 0
                
                for l in range(L):
                    quarterly_salary = params.base_salary[l] / 4
                    quarterly_equity = params.base_salary[l] * params.equity_percent[l] / 4
                    
                    salary_expr += self.headcount[d, l, t] * quarterly_salary * params.burden_rate / 1000
                    equity_expr += self.headcount[d, l, t] * quarterly_equity / 1000
                
                self.constraints.append(self.salary_cost[d, t] == salary_expr)
                self.constraints.append(self.equity_cost[d, t] == equity_expr)
                
                # Total comp = salary + equity + retention bonus
                self.constraints.append(
                    self.total_comp[d, t] == self.salary_cost[d, t] + 
                    self.equity_cost[d, t] + self.retention_bonus[d, t]
                )
                
                # Hiring costs
                for l in range(L):
                    total_hiring += self.hires[d, l, t] * params.hiring_cost[l] / 1000
                
                # Severance
                for l in range(L):
                    severance_per_person = params.base_salary[l] * 0.25 / 1000
                    total_severance += self.layoffs[d, l, t] * severance_per_person
                
                # Training cost
                base_training = self.total_by_division[d, t] * params.training_budget_per_head / 1000
                self.constraints.append(
                    self.training_cost[d, t] == base_training + self.training_extra[d, t]
                )
                
                # Contractor costs
                contractor_rate = params.base_salary[1] * 1.5 / 4 / 1000
                self.constraints.append(
                    self.contractor_cost[d, t] == self.contractors[d, t] * contractor_rate
                )
            
            self.constraints.append(self.total_hiring_cost[t] == total_hiring)
            self.constraints.append(self.severance_cost[t] == total_severance)
            
            # Total HR cost
            self.constraints.append(
                self.total_hr_cost[t] == cp.sum(self.total_comp[:, t]) + 
                self.total_hiring_cost[t] + cp.sum(self.training_cost[:, t]) +
                cp.sum(self.contractor_cost[:, t]) + self.severance_cost[t]
            )
            
            # Budget constraint
            self.constraints.append(self.total_hr_cost[t] <= params.quarterly_hr_budget)
        
        # Retention bonus caps
        for d in range(D):
            for t in range(T):
                self.constraints.append(
                    self.retention_bonus[d, t] <= 0.05 * self.salary_cost[d, t]
                )
        
        # Training extra caps
        for d in range(D):
            for t in range(T):
                base = self.total_by_division[d, t] * params.training_budget_per_head / 1000
                self.constraints.append(self.training_extra[d, t] <= base)
    
    def _add_productivity_constraints(self):
        """Productivity and revenue calculations."""
        T, D, L = self.T, self.D, self.L
        params = self.params
        
        for t in range(T):
            total_prod = 0
            
            for d in range(D):
                div_prod = 0
                for l in range(L):
                    div_prod += (self.headcount[d, l, t] * 
                                params.level_productivity[l] * 
                                params.division_productivity[d])
                
                # Contractors (80% effective)
                div_prod += (self.contractors[d, t] * 
                            params.level_productivity[1] * 
                            params.division_productivity[d] * 0.8)
                
                self.constraints.append(self.productivity_score[d, t] == div_prod)
                total_prod += div_prod
            
            self.constraints.append(self.total_productivity[t] == total_prod)
            
            # Effective productivity (minus ramp penalty)
            ramp_penalty = 0
            for d in range(D):
                for l in range(L):
                    ramp_factor = params.ramp_time[l] / 4 * 0.5
                    ramp_penalty += (self.hires[d, l, t] * 
                                    params.level_productivity[l] * 
                                    params.division_productivity[d] * 
                                    ramp_factor)
            
            self.constraints.append(
                self.effective_productivity[t] == self.total_productivity[t] - ramp_penalty
            )
            
            # Revenue contribution
            self.constraints.append(
                self.revenue_contribution[t] == self.effective_productivity[t] * 
                params.revenue_per_productivity_unit
            )
    
    def _add_capacity_constraints(self):
        """Capacity constraints."""
        T, D, L = self.T, self.D, self.L
        params = self.params
        
        for t in range(T):
            self.constraints.append(
                cp.sum(self.hires[:, :, t]) <= params.max_hires_per_quarter
            )
            
            self.constraints.append(
                cp.sum(self.contractors[:, t]) <= 0.15 * self.total_headcount[t]
            )
        
        for t in range(1, T):
            self.constraints.append(
                cp.sum(self.hires[:, :, t]) <= 2 * cp.sum(self.hires[:, :, t-1]) + 100
            )
    
    def _add_policy_constraints(self):
        """Business policy constraints."""
        T, D, L = self.T, self.D, self.L
        params = self.params
        
        for t in range(T):
            attrition_score = 0
            for d in range(D):
                for l in range(L):
                    weight = params.level_productivity[l]
                    attrition_score += self.attrition[d, l, t] * weight
            
            self.constraints.append(self.attrition_risk[t] == attrition_score)
            
            self.constraints.append(
                cp.sum(self.layoffs[:, :, t]) <= 0.02 * self.total_headcount[t]
            )
        
        for t in range(1, T):
            self.constraints.append(
                self.total_headcount[t] <= 1.10 * self.total_headcount[t-1]
            )
            self.constraints.append(
                self.total_headcount[t] >= 0.95 * self.total_headcount[t-1]
            )
    
    # =========================================================================
    # OBJECTIVE FUNCTIONS
    # =========================================================================
    
    def set_objective(self,
                      objective_type: HRObjectiveType,
                      custom_objective: Optional[cp.Expression] = None,
                      weights: Optional[Dict[str, float]] = None):
        """Set the optimization objective."""
        self.objective_type = objective_type
        
        if objective_type == HRObjectiveType.MINIMIZE_TOTAL_COST:
            objective = cp.Minimize(cp.sum(self.total_hr_cost))
            
        elif objective_type == HRObjectiveType.MAXIMIZE_PRODUCTIVITY:
            objective = cp.Maximize(cp.sum(self.effective_productivity))
            
        elif objective_type == HRObjectiveType.MAXIMIZE_OUTPUT:
            objective = cp.Maximize(cp.sum(self.revenue_contribution))
            
        elif objective_type == HRObjectiveType.MINIMIZE_ATTRITION_RISK:
            objective = cp.Minimize(cp.sum(self.attrition_risk))
            
        elif objective_type == HRObjectiveType.MAXIMIZE_CAPACITY:
            objective = cp.Maximize(cp.sum(self.total_productivity))
            
        elif objective_type == HRObjectiveType.BALANCED_SCORECARD:
            w = weights or {"productivity": 0.4, "cost": 0.3, "retention": 0.3}
            
            prod_term = cp.sum(self.effective_productivity) / 10000
            cost_term = -cp.sum(self.total_hr_cost) / 1000
            retention_term = -cp.sum(self.attrition_risk) / 1000
            
            objective = cp.Maximize(
                w["productivity"] * prod_term +
                w["cost"] * cost_term +
                w["retention"] * retention_term
            )
            
        elif objective_type == HRObjectiveType.CUSTOM:
            if custom_objective is None:
                raise ValueError("Custom objective required")
            objective = custom_objective
        else:
            raise ValueError(f"Unknown objective: {objective_type}")
        
        self.problem = cp.Problem(objective, self.constraints)
        return self
    
    def add_constraint(self, constraint: cp.Constraint):
        """Add additional constraint."""
        self.constraints.append(constraint)
        if self.problem is not None:
            self.problem = cp.Problem(self.problem.objective, self.constraints)
        return self
    
    def set_headcount_target(self, division: int, target: float, 
                             period: Optional[int] = None):
        """Set target headcount for a division."""
        if period is not None:
            self.add_constraint(self.total_by_division[division, period] >= target * 0.95)
            self.add_constraint(self.total_by_division[division, period] <= target * 1.05)
        else:
            for t in range(self.T):
                self.add_constraint(self.total_by_division[division, t] >= target * 0.95)
        return self
    
    def set_engineering_ratio(self, min_ratio: float):
        """Set minimum ratio of engineering to total headcount."""
        for t in range(self.T):
            self.add_constraint(
                self.total_by_division[0, t] >= min_ratio * self.total_headcount[t]
            )
        return self
    
    def freeze_hiring(self, divisions: Optional[List[int]] = None):
        """Freeze hiring for specified divisions."""
        divs = divisions or list(range(self.D))
        for d in divs:
            for l in range(self.L):
                for t in range(self.T):
                    self.add_constraint(self.hires[d, l, t] == 0)
        return self
    
    # =========================================================================
    # SOLVE AND RESULTS
    # =========================================================================
    
    def solve(self, solver=None, verbose: bool = False, **kwargs):
        """
        Solve the optimization problem.

        The model may trigger a warning about high-dimensional expressions defaulting
        to SCIPY backend for canonicalization. This is harmless - it refers to how
        CVXPY processes the problem internally, not the solver used. The problem
        still solves correctly and efficiently.
        """
        if self.problem is None:
            raise ValueError("Must set objective before solving")

        try:
            # Suppress the high-dimensional expression warning (it's harmless)
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='.*dimension greater than 2.*')

                # Use CLARABEL solver by default for better performance
                if solver is None:
                    try:
                        result = self.problem.solve(solver=cp.CLARABEL, verbose=verbose, **kwargs)
                    except (cp.SolverError, AttributeError):
                        # If CLARABEL fails or not available, use default solver
                        result = self.problem.solve(verbose=verbose, **kwargs)
                else:
                    result = self.problem.solve(solver=solver, verbose=verbose, **kwargs)

            return result
        except cp.SolverError as e:
            print(f"Solver error: {e}")
            return None
    
    def get_results(self) -> Dict:
        """Extract optimization results."""
        if self.problem is None or self.problem.status not in ['optimal', 'optimal_inaccurate']:
            return {"status": self.problem.status if self.problem else "not_solved"}
        
        results = {
            "status": self.problem.status,
            "optimal_value": self.problem.value,
            "objective_type": self.objective_type.value if self.objective_type else None,
            
            "headcount": self.headcount.value,
            "total_by_division": self.total_by_division.value,
            "total_by_level": self.total_by_level.value,
            "total_headcount": self.total_headcount.value,
            "total_fte": self.total_fte.value,
            
            "hires": self.hires.value,
            "attrition": self.attrition.value,
            "promotions": self.promotions.value,
            "layoffs": self.layoffs.value,
            "contractors": self.contractors.value,
            
            "salary_cost": self.salary_cost.value,
            "equity_cost": self.equity_cost.value,
            "total_comp": self.total_comp.value,
            "total_hiring_cost": self.total_hiring_cost.value,
            "training_cost": self.training_cost.value,
            "contractor_cost": self.contractor_cost.value,
            "total_hr_cost": self.total_hr_cost.value,
            "severance_cost": self.severance_cost.value,
            "retention_bonus": self.retention_bonus.value,
            "training_extra": self.training_extra.value,
            
            "productivity_score": self.productivity_score.value,
            "total_productivity": self.total_productivity.value,
            "effective_productivity": self.effective_productivity.value,
            "revenue_contribution": self.revenue_contribution.value,
            
            "attrition_risk": self.attrition_risk.value,
        }
        
        results["revenue_per_employee"] = (
            results["revenue_contribution"] * 1000 / results["total_fte"]
        )
        
        return results
    
    def print_workforce_summary(self):
        """Print formatted summary."""
        results = self.get_results()
        
        if results["status"] not in ['optimal', 'optimal_inaccurate']:
            print(f"Problem status: {results['status']}")
            return
        
        params = self.params
        
        print("=" * 80)
        print("WORKFORCE PLANNING OPTIMIZATION RESULTS")
        print("=" * 80)
        print(f"Objective: {results['objective_type']}")
        print(f"Optimal Value: {results['optimal_value']:,.2f}")
        print()
        
        # Headcount by Division
        print("-" * 80)
        print("HEADCOUNT BY DIVISION")
        print("-" * 80)
        print(f"{'Division':<25} | " + " | ".join([f"Q{t+1:>7d}" for t in range(self.T)]))
        print("-" * 80)
        for d in range(self.D):
            row = f"{params.division_names[d]:<25} | "
            row += " | ".join([f"{results['total_by_division'][d,t]:>8,.0f}" 
                              for t in range(self.T)])
            print(row)
        print("-" * 80)
        row = f"{'TOTAL HEADCOUNT':<25} | "
        row += " | ".join([f"{results['total_headcount'][t]:>8,.0f}" for t in range(self.T)])
        print(row)
        row = f"{'+ Contractors':<25} | "
        row += " | ".join([f"{np.sum(results['contractors'][:,t]):>8,.0f}" for t in range(self.T)])
        print(row)
        row = f"{'= TOTAL FTE':<25} | "
        row += " | ".join([f"{results['total_fte'][t]:>8,.0f}" for t in range(self.T)])
        print(row)
        print()
        
        # Headcount by Level
        print("-" * 80)
        print("HEADCOUNT BY LEVEL")
        print("-" * 80)
        print(f"{'Level':<25} | " + " | ".join([f"Q{t+1:>7d}" for t in range(self.T)]))
        print("-" * 80)
        for l in range(self.L):
            row = f"{params.level_names[l]:<25} | "
            row += " | ".join([f"{results['total_by_level'][l,t]:>8,.0f}" 
                              for t in range(self.T)])
            print(row)
        print()
        
        # Hiring Plan
        print("-" * 80)
        print("HIRING PLAN (by Division)")
        print("-" * 80)
        print(f"{'Division':<25} | " + " | ".join([f"Q{t+1:>7d}" for t in range(self.T)]))
        print("-" * 80)
        for d in range(self.D):
            total_hires = np.sum(results['hires'][d, :, :], axis=0)
            row = f"{params.division_names[d]:<25} | "
            row += " | ".join([f"{total_hires[t]:>8,.0f}" for t in range(self.T)])
            print(row)
        print("-" * 80)
        total_all = [np.sum(results['hires'][:, :, t]) for t in range(self.T)]
        row = f"{'TOTAL HIRES':<25} | "
        row += " | ".join([f"{h:>8,.0f}" for h in total_all])
        print(row)
        print()
        
        # Cost Summary
        print("-" * 80)
        print("COST SUMMARY ($M)")
        print("-" * 80)
        print(f"{'Category':<25} | " + " | ".join([f"Q{t+1:>9d}" for t in range(self.T)]))
        print("-" * 80)
        
        cost_items = [
            ("Salary (w/ burden)", np.sum(results['salary_cost'], axis=0)),
            ("Equity Compensation", np.sum(results['equity_cost'], axis=0)),
            ("Retention Bonuses", np.sum(results['retention_bonus'], axis=0)),
            ("Total Compensation", np.sum(results['total_comp'], axis=0)),
            ("Hiring Costs", results['total_hiring_cost']),
            ("Training", np.sum(results['training_cost'], axis=0)),
            ("Contractors", np.sum(results['contractor_cost'], axis=0)),
            ("TOTAL HR COST", results['total_hr_cost']),
        ]
        
        for item, values in cost_items:
            row = f"{item:<25} | "
            row += " | ".join([f"${values[t]:>9,.1f}" for t in range(self.T)])
            print(row)
        print()
        
        # Productivity & Revenue
        print("-" * 80)
        print("PRODUCTIVITY & OUTPUT")
        print("-" * 80)
        print(f"{'Metric':<25} | " + " | ".join([f"Q{t+1:>11d}" for t in range(self.T)]))
        print("-" * 80)
        
        metrics = [
            ("Effective Productivity", results['effective_productivity'], "{:>11,.0f}"),
            ("Revenue ($M)", results['revenue_contribution'], "${:>10,.1f}"),
            ("Revenue/Employee ($K)", results['revenue_per_employee'], "${:>10,.0f}"),
        ]
        
        for item, values, fmt in metrics:
            row = f"{item:<25} | "
            row += " | ".join([fmt.format(values[t]) for t in range(self.T)])
            print(row)
        print()
        
        # Summary
        print("-" * 80)
        print("ANNUAL SUMMARY")
        print("-" * 80)
        
        annual_cost = np.sum(results['total_hr_cost'])
        annual_revenue = np.sum(results['revenue_contribution'])
        avg_headcount = np.mean(results['total_headcount'])
        total_hires_annual = np.sum(results['hires'])
        opening_hc = np.sum(params.opening_headcount)
        
        print(f"Annual HR Cost:              ${annual_cost:>10,.1f}M")
        print(f"Annual Revenue Contribution: ${annual_revenue:>10,.1f}M")
        print(f"HR ROI (Revenue/Cost):       {annual_revenue / annual_cost:>10.2f}x")
        print(f"Average Headcount:           {avg_headcount:>10,.0f}")
        print(f"Total Hires (Year):          {total_hires_annual:>10,.0f}")
        print(f"Net Headcount Change:        {results['total_headcount'][-1] - opening_hc:>+10,.0f}")
        print(f"Cost per Employee (Annual):  ${annual_cost * 1000 / (avg_headcount * 4):>10,.0f}K")
        
        eng_ratio = results['total_by_division'][0, -1] / results['total_headcount'][-1]
        print(f"Final Engineering Ratio:     {eng_ratio:>10.1%}")
        
        print("=" * 80)


# =============================================================================
# EXAMPLE SCENARIOS
# =============================================================================

def run_cost_optimization():
    """Minimize total HR costs."""
    print("\n" + "="*80)
    print("SCENARIO 1: Minimize Total HR Cost")
    print("="*80 + "\n")
    
    model = WorkforcePlanningModel()
    model.set_objective(HRObjectiveType.MINIMIZE_TOTAL_COST)
    model.add_constraint(cp.sum(model.effective_productivity) >= 30000)
    
    model.solve(verbose=False)
    model.print_workforce_summary()
    return model


def run_productivity_optimization():
    """Maximize productivity."""
    print("\n" + "="*80)
    print("SCENARIO 2: Maximize Productivity")
    print("="*80 + "\n")
    
    model = WorkforcePlanningModel()
    model.set_objective(HRObjectiveType.MAXIMIZE_PRODUCTIVITY)
    model.solve(verbose=False)
    model.print_workforce_summary()
    return model


def run_balanced_optimization():
    """Balanced scorecard."""
    print("\n" + "="*80)
    print("SCENARIO 3: Balanced Scorecard")
    print("="*80 + "\n")
    
    model = WorkforcePlanningModel()
    model.set_objective(
        HRObjectiveType.BALANCED_SCORECARD,
        weights={"productivity": 0.5, "cost": 0.25, "retention": 0.25}
    )
    model.solve(verbose=False)
    model.print_workforce_summary()
    return model


def run_engineering_growth():
    """Engineering growth priority."""
    print("\n" + "="*80)
    print("SCENARIO 4: Engineering Growth Priority")
    print("="*80 + "\n")
    
    model = WorkforcePlanningModel()
    model.set_objective(HRObjectiveType.MAXIMIZE_PRODUCTIVITY)
    model.set_engineering_ratio(min_ratio=0.45)
    model.set_headcount_target(division=0, target=5000, period=3)
    model.solve(verbose=False)
    model.print_workforce_summary()
    return model


if __name__ == "__main__":
    print("\n" + "#"*80)
    print("# WORKFORCE PLANNING OPTIMIZATION MODEL")
    print("# CVXPY-Based HR Resource Allocation Framework")
    print("#"*80)
    
    model1 = run_cost_optimization()
    model2 = run_productivity_optimization()
    model3 = run_balanced_optimization()
    model4 = run_engineering_growth()
    
    print("\n" + "="*80)
    print("All scenarios completed!")
    print("="*80)
