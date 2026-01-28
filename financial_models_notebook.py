"""
Financial Models Interactive Notebook
======================================
A comprehensive marimo notebook for exploring and understanding financial optimization models.

This notebook provides:
- Interactive parameter controls for both MacBook and Workforce models
- Real-time visualization of optimization results
- Educational explanations of CVXPY optimization
- Step-by-step analysis of model constraints and objectives
"""

import marimo

__generated_with = "0.19.6"
app = marimo.App(width="medium")


@app.cell
def _():
    """Import all dependencies"""
    import marimo as mo
    import numpy as np
    import sys

    # Import our models
    sys.path.append('src/models')
    sys.path.append('src/visualization')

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
    return (
        HRObjectiveType,
        HRParameters,
        MacBookFinancialModel,
        MacBookParameters,
        ObjectiveType,
        WorkforcePlanningModel,
        calculate_macbook_kpis,
        calculate_workforce_kpis,
        create_balance_sheet_chart,
        create_cashflow_chart,
        create_headcount_by_division_chart,
        create_headcount_by_level_chart,
        create_hiring_plan_chart,
        create_hr_cost_chart,
        create_income_statement_chart,
        create_production_sales_charts,
        create_productivity_chart,
        mo,
    )


@app.cell
def _(mo):
    """Introduction and educational content"""
    mo.md(
        """
        # Financial Optimization Models Explorer

        ## Introduction to Convex Optimization with CVXPY

        This notebook demonstrates **convex optimization** applied to real-world business problems.
        We'll explore two sophisticated models:

        1. **MacBook Business Unit Financial Model** - Multi-period financial planning with production,
           inventory, and balance sheet optimization
        2. **Workforce Planning Model** - HR resource allocation across divisions, levels, and time periods

        Both models use **CVXPY**, a Python library for convex optimization, which allows us to:
        - Define decision variables (what we want to optimize)
        - Specify constraints (business rules and limitations)
        - Choose an objective function (what we want to maximize or minimize)
        - Solve the problem to find the optimal solution

        ### Why Convex Optimization?

        Convex optimization problems have a unique property: **any local optimum is a global optimum**.
        This means when we find a solution, we know it's the best possible solution, not just a local peak.

        Let's dive in! 👇
        """
    )
    return


@app.cell
def _(mo):
    """MacBook model section header"""
    mo.md(
        """
        ---
        ## Part 1: MacBook Business Unit Financial Model

        This model optimizes production, sales, and financial decisions for Apple's MacBook
        business unit over 4 quarters.

        ### Model Parameters

        Adjust these parameters to see how the optimization changes. The model will automatically
        re-solve when you change any parameter.
        """
    )
    return


@app.cell
def _(mo):
    """MacBook model parameter controls"""
    # Objective selection
    macbook_objective = mo.ui.dropdown(
        options={
            "Maximize Net Income": "MAXIMIZE_NET_INCOME",
            "Maximize Free Cash Flow": "MAXIMIZE_FREE_CASH_FLOW",
            "Maximize Gross Margin": "MAXIMIZE_GROSS_MARGIN",
            "Minimize Inventory": "MINIMIZE_INVENTORY",
        },
        value="Maximize Net Income",
        label="Optimization Objective"
    )

    # Cost parameters
    fixed_costs = mo.ui.slider(
        start=500, stop=1200, step=50, value=800,
        label="Fixed Operating Costs ($M/quarter)",
        show_value=True
    )

    rd_costs = mo.ui.slider(
        start=300, stop=800, step=50, value=500,
        label="R&D Costs ($M/quarter)",
        show_value=True
    )

    # Financial constraints
    min_cash = mo.ui.slider(
        start=200, stop=1000, step=50, value=500,
        label="Minimum Cash Balance ($M)",
        show_value=True
    )

    tax_rate = mo.ui.slider(
        start=0.10, stop=0.35, step=0.01, value=0.21,
        label="Corporate Tax Rate",
        show_value=True
    )

    # Display controls
    mo.vstack([
        mo.md("**Objective Function:**"),
        macbook_objective,
        mo.md("**Cost Parameters:**"),
        fixed_costs,
        rd_costs,
        mo.md("**Financial Constraints:**"),
        min_cash,
        tax_rate,
    ])
    return fixed_costs, macbook_objective, min_cash, rd_costs, tax_rate


@app.cell
def _(
    MacBookFinancialModel,
    MacBookParameters,
    ObjectiveType,
    fixed_costs,
    macbook_objective,
    min_cash,
    rd_costs,
    tax_rate,
):
    """Build and solve MacBook model"""
    # Create parameters with user inputs
    macbook_params = MacBookParameters(
        fixed_operating_costs=fixed_costs.value,
        rd_costs=rd_costs.value,
        min_cash_balance=min_cash.value,
        tax_rate=tax_rate.value,
    )

    # Build model
    macbook_model = MacBookFinancialModel(params=macbook_params)

    # Set objective based on user selection
    obj_map = {
        "MAXIMIZE_NET_INCOME": ObjectiveType.MAXIMIZE_NET_INCOME,
        "MAXIMIZE_FREE_CASH_FLOW": ObjectiveType.MAXIMIZE_FREE_CASH_FLOW,
        "MAXIMIZE_GROSS_MARGIN": ObjectiveType.MAXIMIZE_GROSS_MARGIN,
        "MINIMIZE_INVENTORY": ObjectiveType.MINIMIZE_INVENTORY,
    }

    macbook_model.set_objective(obj_map[macbook_objective.value])

    # Solve
    macbook_optimal_value = macbook_model.solve(verbose=False)
    macbook_results = macbook_model.get_results()
    return macbook_optimal_value, macbook_params, macbook_results


@app.cell
def _(macbook_objective, macbook_optimal_value, macbook_results, mo):
    """Display MacBook optimization status"""
    if macbook_results["status"] == "optimal":
        mo.callout(
            mo.md(f"""
            ✅ **Optimization Successful!**

            **Objective:** {macbook_objective.value.replace('_', ' ').title()}
            **Optimal Value:** ${macbook_optimal_value:,.2f}M

            The solver found the best possible solution given the constraints.
            """),
            kind="success"
        )
    else:
        mo.callout(
            mo.md(f"⚠️ **Optimization Status:** {macbook_results['status']}"),
            kind="warn"
        )
    return


@app.cell
def _(create_production_sales_charts, macbook_params, macbook_results):
    """Generate production and sales charts"""
    production_chart, sales_chart = create_production_sales_charts(
        macbook_results,
        macbook_params.product_names
    )
    return production_chart, sales_chart


@app.cell
def _(mo, production_chart, sales_chart):
    """Display production and sales analysis"""
    mo.vstack([
        mo.md("### 📊 Production and Sales Analysis"),
        mo.ui.plotly(production_chart),
        mo.ui.plotly(sales_chart),
    ])
    return


@app.cell
def _(
    create_balance_sheet_chart,
    create_cashflow_chart,
    create_income_statement_chart,
    macbook_results,
):
    """Generate financial statement charts"""
    income_fig = create_income_statement_chart(macbook_results)
    balance_fig = create_balance_sheet_chart(macbook_results)
    cashflow_fig = create_cashflow_chart(macbook_results)
    return balance_fig, cashflow_fig, income_fig


@app.cell
def _(balance_fig, cashflow_fig, income_fig, mo):
    """Display financial statements"""
    mo.vstack([
        mo.md("### 📈 Financial Statements"),
        mo.ui.plotly(income_fig),
        mo.ui.plotly(balance_fig),
        mo.ui.plotly(cashflow_fig),
    ])
    return


@app.cell
def _(calculate_macbook_kpis, macbook_results, mo):
    """Calculate and display MacBook KPIs"""
    kpis = calculate_macbook_kpis(macbook_results)

    mo.md(f"""
    ### 📊 Key Performance Indicators

    | Metric | Value |
    |--------|-------|
    | **Total Revenue (Annual)** | ${kpis['total_revenue']:,.1f}M |
    | **Total Net Income (Annual)** | ${kpis['total_net_income']:,.1f}M |
    | **Total Free Cash Flow (Annual)** | ${kpis['total_fcf']:,.1f}M |
    | **Net Profit Margin** | {kpis['net_margin']:.1f}% |
    | **Return on Assets (ROA)** | {kpis['roa']:.1f}% |
    | **Final Debt/Equity Ratio** | {kpis['final_debt_equity']:.2f} |
    | **Average Assets** | ${kpis['avg_assets']:,.1f}M |
    """)
    return


@app.cell
def _(mo):
    """MacBook model educational content"""
    mo.md(
        """
        ---

        ### 🎓 Understanding the MacBook Model

        #### Decision Variables

        The optimization model makes decisions about:
        - **Production quantities** for each MacBook model per quarter
        - **Sales volumes** to achieve each quarter
        - **Price adjustments** (±20% flexibility from base prices)
        - **Inventory levels** to maintain
        - **Capital expenditures** for capacity expansion
        - **Debt financing** decisions

        #### Constraints

        The model must respect:
        - **Production capacity limits** (manufacturing constraints)
        - **Market demand limits** (can't sell more than demand)
        - **Inventory balance** (production + opening inventory = sales + closing inventory)
        - **Cash flow requirements** (minimum cash balance)
        - **Financial ratios** (debt-to-equity limits)
        - **Accounting identities** (assets = liabilities + equity)

        #### Objective Functions

        You can optimize for different goals:
        - **Maximize Net Income**: Focus on bottom-line profitability
        - **Maximize Free Cash Flow**: Emphasize cash generation
        - **Maximize Gross Margin**: Focus on operational efficiency
        - **Minimize Inventory**: Reduce working capital needs

        Each objective leads to different optimal decisions!
        """
    )
    return


@app.cell
def _(mo):
    """Workforce model section header"""
    mo.md(
        """
        ---
        ## Part 2: Workforce Planning Model

        This model optimizes hiring, promotions, and resource allocation across
        divisions and job levels.

        ### Workforce Model Parameters

        Configure the HR planning parameters below:
        """
    )
    return


@app.cell
def _(mo):
    """Workforce model parameter controls"""
    # Objective selection
    workforce_objective = mo.ui.dropdown(
        options={
            "Minimize Total Cost": "MINIMIZE_TOTAL_COST",
            "Maximize Productivity": "MAXIMIZE_PRODUCTIVITY",
            "Maximize Output": "MAXIMIZE_OUTPUT",
            "Balanced Scorecard": "BALANCED_SCORECARD",
        },
        value="Balanced Scorecard",
        label="HR Optimization Objective"
    )

    # Budget and capacity
    hr_budget = mo.ui.slider(
        start=1000, stop=2000, step=50, value=1500,
        label="Quarterly HR Budget ($M)",
        show_value=True
    )

    max_hires = mo.ui.slider(
        start=400, stop=1200, step=50, value=800,
        label="Max Hires per Quarter",
        show_value=True
    )

    # Strategic targets
    eng_ratio = mo.ui.slider(
        start=0.35, stop=0.55, step=0.01, value=0.40,
        label="Target Engineering Ratio",
        show_value=True
    )

    mo.vstack([
        mo.md("**Objective Function:**"),
        workforce_objective,
        mo.md("**Budget & Capacity:**"),
        hr_budget,
        max_hires,
        mo.md("**Strategic Targets:**"),
        eng_ratio,
    ])
    return eng_ratio, hr_budget, max_hires, workforce_objective


@app.cell
def _(
    HRObjectiveType,
    HRParameters,
    WorkforcePlanningModel,
    eng_ratio,
    hr_budget,
    max_hires,
    workforce_objective,
):
    """Build and solve Workforce model"""
    # Create parameters
    hr_params = HRParameters(
        quarterly_hr_budget=hr_budget.value,
        max_hires_per_quarter=max_hires.value,
    )

    # Build model
    workforce_model = WorkforcePlanningModel(params=hr_params)

    # Set objective
    hr_obj_map = {
        "MINIMIZE_TOTAL_COST": HRObjectiveType.MINIMIZE_TOTAL_COST,
        "MAXIMIZE_PRODUCTIVITY": HRObjectiveType.MAXIMIZE_PRODUCTIVITY,
        "MAXIMIZE_OUTPUT": HRObjectiveType.MAXIMIZE_OUTPUT,
        "BALANCED_SCORECARD": HRObjectiveType.BALANCED_SCORECARD,
    }

    if workforce_objective.value == "BALANCED_SCORECARD":
        workforce_model.set_objective(
            hr_obj_map[workforce_objective.value],
            weights={"productivity": 0.5, "cost": 0.25, "retention": 0.25}
        )
    else:
        workforce_model.set_objective(hr_obj_map[workforce_objective.value])

    # Add engineering ratio constraint
    workforce_model.set_engineering_ratio(min_ratio=eng_ratio.value)

    # Solve
    workforce_optimal_value = workforce_model.solve(verbose=False)
    workforce_results = workforce_model.get_results()
    return hr_params, workforce_optimal_value, workforce_results


@app.cell
def _(mo, workforce_objective, workforce_optimal_value, workforce_results):
    """Display workforce optimization status"""
    if workforce_results["status"] == "optimal":
        mo.callout(
            mo.md(f"""
            ✅ **HR Optimization Successful!**

            **Objective:** {workforce_objective.value.replace('_', ' ').title()}
            **Optimal Value:** {workforce_optimal_value:,.2f}

            Found optimal workforce allocation across all divisions and levels.
            """),
            kind="success"
        )
    else:
        mo.callout(
            mo.md(f"⚠️ **Optimization Status:** {workforce_results['status']}"),
            kind="warn"
        )
    return


@app.cell
def _(
    create_headcount_by_division_chart,
    create_headcount_by_level_chart,
    hr_params,
    workforce_results,
):
    """Generate headcount distribution charts"""
    hc_div_chart = create_headcount_by_division_chart(
        workforce_results,
        hr_params.division_names
    )
    hc_level_chart = create_headcount_by_level_chart(
        workforce_results,
        hr_params.level_names
    )
    return hc_div_chart, hc_level_chart


@app.cell
def _(hc_div_chart, hc_level_chart, mo):
    """Display workforce distribution"""
    mo.vstack([
        mo.md("### 📊 Workforce Distribution"),
        mo.ui.plotly(hc_div_chart),
        mo.ui.plotly(hc_level_chart),
    ])
    return


@app.cell
def _(
    create_hiring_plan_chart,
    create_hr_cost_chart,
    create_productivity_chart,
    workforce_results,
):
    """Generate HR financial and productivity charts"""
    hiring_chart = create_hiring_plan_chart(workforce_results)
    cost_fig = create_hr_cost_chart(workforce_results)
    prod_fig = create_productivity_chart(workforce_results)
    return cost_fig, hiring_chart, prod_fig


@app.cell
def _(cost_fig, hiring_chart, mo, prod_fig):
    """Display HR financial analysis"""
    mo.vstack([
        mo.md("### 💵 Financial Analysis"),
        mo.ui.plotly(hiring_chart),
        mo.ui.plotly(cost_fig),
        mo.ui.plotly(prod_fig),
    ])
    return


@app.cell
def _(calculate_workforce_kpis, hr_params, mo, workforce_results):
    """Calculate and display workforce KPIs"""
    workforce_kpis = calculate_workforce_kpis(
        workforce_results,
        hr_params.opening_headcount
    )

    mo.md(f"""
    ### 📊 Workforce KPIs

    | Metric | Value |
    |--------|-------|
    | **Annual HR Cost** | ${workforce_kpis['annual_hr_cost']:,.1f}M |
    | **Annual Revenue Contribution** | ${workforce_kpis['annual_revenue']:,.1f}M |
    | **HR ROI (Revenue/Cost)** | {workforce_kpis['hr_roi']:.2f}x |
    | **Average Headcount** | {workforce_kpis['avg_headcount']:,.0f} |
    | **Total Hires (Annual)** | {workforce_kpis['total_hires']:,.0f} |
    | **Cost per Employee (Annual)** | ${workforce_kpis['cost_per_employee']:,.0f}K |
    | **Final Engineering Ratio** | {workforce_kpis['final_eng_ratio']:.1%} |
    | **Net Headcount Change** | {workforce_kpis['net_headcount_change']:+,.0f} |
    """)
    return


@app.cell
def _(mo):
    """Workforce model educational content"""
    mo.md(
        """
        ---

        ### 🎓 Understanding the Workforce Planning Model

        #### Decision Variables

        The HR optimization model decides:
        - **Headcount** by division, level, and period
        - **Hiring** quantities across all divisions and levels
        - **Promotions** between levels
        - **Contractor** usage by division
        - **Retention bonuses** to reduce attrition
        - **Training investments** beyond base budget

        #### Constraints

        The model enforces:
        - **Headcount flow conservation** (hires + promotions - attrition - layoffs)
        - **Organizational structure** (manager span of control, reporting ratios)
        - **Budget limits** (total HR cost ≤ quarterly budget)
        - **Capacity constraints** (max hires per quarter, contractor limits)
        - **Business policies** (minimum headcount, attrition bounds, growth limits)
        - **Senior talent density** (minimum % of senior/staff ICs)

        #### Objective Functions

        Different HR objectives optimize for:
        - **Minimize Total Cost**: Lean staffing within constraints
        - **Maximize Productivity**: Optimize for output capacity
        - **Maximize Output**: Focus on revenue contribution
        - **Balanced Scorecard**: Multi-objective optimization balancing productivity, cost, and retention

        The optimal solution changes dramatically based on the objective!
        """
    )
    return


@app.cell
def _(mo):
    """CVXPY educational content"""
    mo.md(
        """
        ---

        ## 🔬 How CVXPY Optimization Works

        ### The Optimization Process

        Both models follow the same fundamental process:

        1. **Define Decision Variables**
           - What we can control (production, hiring, pricing, etc.)
           - These are represented as CVXPY `Variable` objects

        2. **Specify Constraints**
           - Business rules (capacity limits, budget caps)
           - Physical laws (inventory balance, cash flow)
           - Policy requirements (minimum ratios, maximum leverage)
           - All constraints must be **convex** (or affine)

        3. **Choose Objective Function**
           - What we want to optimize (maximize profit, minimize cost)
           - Must be a **convex function** (for minimization) or **concave** (for maximization)

        4. **Solve with CVXPY**
           - CVXPY transforms the problem into a standard form
           - Calls a numerical solver (ECOS, SCS, OSQP, etc.)
           - Returns the optimal values for all decision variables

        ### Why Convex Optimization?

        Convex optimization has unique mathematical properties:

        - **Global Optimality**: Any local optimum is guaranteed to be a global optimum
        - **Efficient Solving**: Polynomial-time algorithms exist for convex problems
        - **Scalability**: Can handle thousands of variables and constraints
        - **Reliability**: Solvers are mature, fast, and numerically stable

        ### Discipline Convex Programming (DCP)

        CVXPY enforces **DCP rules** to ensure problems remain convex:

        - Variables can only appear in specific ways
        - Operations must preserve convexity
        - Composition rules determine valid expressions

        If you violate DCP rules, CVXPY will raise an error before solving!

        ### Real-World Applications

        Convex optimization powers:
        - Portfolio optimization in finance
        - Supply chain and logistics planning
        - Machine learning (SVM, regression, neural network training)
        - Control systems and robotics
        - Network design and resource allocation
        - Energy grid optimization

        And now... business financial planning! 🚀
        """
    )
    return


@app.cell
def _(mo):
    """Experimentation guide"""
    mo.md(
        """
        ---

        ## 🎯 Experiment & Explore

        ### Try These Experiments:

        #### MacBook Model:
        1. **Cost Pressure**: Increase R&D costs to $700M - how does the model adjust production?
        2. **Cash Constraints**: Lower minimum cash to $200M - does it unlock more investment?
        3. **Tax Changes**: Increase tax rate to 30% - how much does net income drop?
        4. **Objective Comparison**: Switch between objectives - which products get prioritized?

        #### Workforce Model:
        1. **Budget Cuts**: Reduce HR budget to $1,200M - where do headcount cuts happen?
        2. **Hiring Freeze**: Set max hires to 400 - can the model still hit targets?
        3. **Engineering Focus**: Increase engineering ratio to 50% - what's the cost impact?
        4. **Objective Trade-offs**: Compare "Minimize Cost" vs "Maximize Productivity"

        ### Questions to Explore:

        - How sensitive are the models to parameter changes?
        - What constraints are "binding" (limiting the solution)?
        - How do different objectives lead to different strategies?
        - Can you find infeasible parameter combinations?

        **Pro tip**: Change one parameter at a time to understand its isolated impact!
        """
    )
    return


@app.cell
def _(mo):
    """Resources and next steps"""
    mo.md(
        """
        ---

        ## 📚 Further Learning

        ### CVXPY Resources:
        - [CVXPY Documentation](https://www.cvxpy.org/)
        - [DCP Tutorial](https://dcp.stanford.edu/)
        - [Convex Optimization Book](https://web.stanford.edu/~boyd/cvxbook/) (Boyd & Vandenberghe)

        ### Financial Modeling:
        - Corporate Finance textbooks (Brealey, Myers, Allen)
        - Workforce planning best practices
        - Operations research applications

        ### Next Steps:
        - Add more sophisticated constraints (seasonality, market dynamics)
        - Include uncertainty (stochastic optimization)
        - Multi-period planning with longer horizons
        - Integration with real company data

        ---

        **Built with ❤️ using marimo and CVXPY**
        """
    )
    return


if __name__ == "__main__":
    app.run()
