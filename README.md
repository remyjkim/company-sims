# Financial Optimization Models - Interactive Notebook

A comprehensive interactive notebook for exploring CVXPY-based financial optimization models using marimo.

## 🌐 Live Demo

**Try the notebook now:** https://static.marimo.app/static/macbook-cvxpy-pmcl

No installation required - runs entirely in your browser!

![](./assets/workforce_opt.png)

## Motivation: Building a "Company OS"

This project is inspired by **Tobias Lütke's "Shopify OS"** - a computational model of Shopify's entire business that he uses to make strategic decisions.

As Tobi explains in [this podcast with David Senra](https://youtu.be/ZSM2uFnJ5bs?t=1614):

> *"We built a model of the entire company... It's incredibly useful because it forces you to be explicit about your assumptions. When you're making decisions, you often have implicit assumptions you don't realize. Building the model makes them explicit, and then you can examine them."*

### Why Model Your Company?

1. **Make Assumptions Explicit** - Financial models force you to articulate assumptions that are usually implicit
2. **Test Strategies** - Run scenarios before committing resources: "What if we double R&D? What if demand drops 20%?"
3. **Align Teams** - Create shared understanding of business mechanics and objectives
4. **Review Constraints** - Identify which constraints are truly binding vs. which are self-imposed
5. **Optimize Trade-offs** - Quantify trade-offs between competing objectives (growth vs. profitability, headcount vs. productivity)

This project demonstrates these principles with two realistic business models:

- **MacBook Business Unit** - Production, inventory, and financial planning
- **Workforce Planning** - Headcount allocation and resource optimization

Both models use **convex optimization** (via CVXPY) to find mathematically optimal solutions given your constraints and objectives.

## Overview

This project contains two sophisticated optimization models:

1. **MacBook Business Unit Financial Model** - Multi-period financial planning with production, inventory, and balance sheet optimization
2. **Workforce Planning Model** - HR resource allocation across divisions, levels, and time periods

Both models demonstrate real-world applications of **convex optimization** using CVXPY.

## Features

![](./assets/objective_function.png)

- 🌐 **Live Web Demo** - Try it instantly at https://static.marimo.app/static/macbook-cvxpy-pmcl
- 🎛️ **Interactive Parameter Controls** - Adjust model parameters with sliders and dropdowns
- 📊 **Real-time Visualizations** - Charts update automatically when parameters change
- 🎓 **Educational Content** - Step-by-step explanations of how optimization works
- ⚡ **Reactive Execution** - marimo's reactive runtime ensures consistency
- 🔬 **Multiple Objectives** - Explore different optimization goals and compare results
- 💻 **Run Anywhere** - Browser (WASM), local Python, or deployed as a web app

## Installation

### Prerequisites

- Python 3.8+
- uv package manager ([install instructions](https://github.com/astral-sh/uv))

### Required Packages

```bash
# Create virtual environment
uv venv

# Install required packages
uv pip install marimo cvxpy numpy pandas plotly
```

## Quick Start

### Option 1: Use the Live Demo (Easiest)

Visit **https://static.marimo.app/static/macbook-cvxpy-pmcl** to use the notebook immediately in your browser - no installation needed!

### Option 2: Run Locally

#### Running the Interactive Notebook

```bash
uv run marimo edit financial_models_notebook.py
```

This will open the notebook in your default browser with an interactive interface.

#### Running as a Script

To execute the models non-interactively:

```bash
uv run python src/models/macbook_financial_model.py
uv run python src/models/workforce_planning_model.py
```

#### Running as an App

To run the notebook as a read-only web app:

```bash
uv run marimo run financial_models_notebook.py
```

### Option 3: Deploy Your Own

You can deploy your own version to marimo's static hosting:

```bash
# Export as standalone WASM HTML
uv run marimo export html-wasm financial_models_notebook.py -o dist/
# Then upload the dist/ folder to your hosting service
```

Or use marimo's built-in publishing:

```bash
uv run marimo publish financial_models_notebook.py
```

## Project Structure

```
company-sims/
├── src/
│   ├── models/
│   │   ├── macbook_financial_model.py      # MacBook financial optimization model
│   │   └── workforce_planning_model.py     # Workforce planning optimization model
│   └── visualization/
│       ├── __init__.py
│       └── charts.py                        # Reusable chart generation functions
├── financial_models_notebook.py             # Main interactive marimo notebook
└── README.md                                # This file
```

## Model Details

### MacBook Financial Model

**Decision Variables:**

- Production quantities by product and quarter
- Sales volumes
- Price adjustments (±20% flexibility)
- Inventory levels
- Capital expenditures
- Debt financing decisions

**Constraints:**

- Production capacity limits
- Market demand constraints
- Inventory balance equations
- Minimum cash requirements
- Debt-to-equity ratio limits
- Accounting identities (balance sheet)

**Objectives:**

- Maximize Net Income
- Maximize Free Cash Flow
- Maximize Gross Margin
- Minimize Inventory

### Workforce Planning Model

**Decision Variables:**

- Headcount by division, level, and period
- Hiring quantities
- Promotions between levels
- Contractor usage
- Retention bonuses
- Training investments

**Constraints:**

- Headcount flow conservation
- Organizational structure (span of control)
- Budget limits
- Hiring capacity constraints
- Senior talent density requirements
- Growth rate limits

**Objectives:**

- Minimize Total Cost
- Maximize Productivity
- Maximize Output (Revenue)
- Balanced Scorecard (multi-objective)

## Usage Examples

### The "Company OS" Workflow

Following Tobi Lütke's approach, use the notebook to:

1. **Question Assumptions** - "Is our minimum cash balance requirement too conservative?"
2. **Test Scenarios** - "What if we increase R&D by 40%? How does it affect profitability?"
3. **Compare Strategies** - Switch objectives to see how different goals change optimal decisions
4. **Find Constraints** - Identify which constraints are actually limiting your optimal solution

### MacBook Model - Scenario Analysis

Try these parameter combinations to explore different scenarios:

**Scenario 1: Cost Optimization**

- Fixed Costs: $600M
- R&D Costs: $400M
- Objective: Maximize Net Income

**Scenario 2: Cash Flow Focus**

- Minimum Cash: $300M
- Tax Rate: 25%
- Objective: Maximize Free Cash Flow

**Scenario 3: Lean Inventory**

- Objective: Minimize Inventory
- Compare production vs sales patterns

### Workforce Model - Strategic Planning

**Scenario 1: Growth Mode**

- HR Budget: $1,800M
- Max Hires: 1,000/quarter
- Objective: Maximize Productivity

**Scenario 2: Cost Control**

- HR Budget: $1,200M
- Engineering Ratio: 45%
- Objective: Minimize Total Cost

**Scenario 3: Balanced Approach**

- Objective: Balanced Scorecard
- Adjust weights for productivity, cost, retention

## Understanding the Results

### Key Metrics - MacBook Model

- **Total Revenue**: Sum of revenue across all quarters
- **Net Income**: Bottom-line profitability
- **Free Cash Flow**: Operating CF - CapEx
- **ROA**: Return on Assets (annualized)
- **Debt/Equity Ratio**: Financial leverage

### Key Metrics - Workforce Model

- **HR ROI**: Revenue contribution / HR cost
- **Cost per Employee**: Fully-burdened annual cost
- **Engineering Ratio**: % of total headcount
- **Net Headcount Change**: Growth/contraction over planning period

## Technical Details

### Optimization Solver

Both models use CVXPY with automatic solver selection. Common solvers include:

- ECOS (default for most problems)
- SCS (for larger problems)
- OSQP (for quadratic programs)

### Convexity

All constraints and objectives are formulated to satisfy Disciplined Convex Programming (DCP) rules, ensuring:

- Global optimality
- Fast solving (polynomial time)
- Numerical stability

### Performance

- MacBook model: ~200 variables, ~400 constraints, solves in <1s
- Workforce model: ~700 variables, ~1000 constraints, solves in <2s

## Building Your Own "Company OS"

### Start with Your Business

These models are templates. To build your own "Company OS":

1. **Identify Your Key Decisions** - What do you control? (hiring, pricing, production, marketing spend)
2. **Map Your Constraints** - What are your limits? (budget, capacity, market demand, regulations)
3. **Define Objectives** - What are you optimizing for? (profit, growth, market share, cash flow)
4. **Make Assumptions Explicit** - Write them as parameters in the model
5. **Iterate** - Start simple, add complexity as needed

### Extending the Models

#### Adding New Constraints

```python
model.add_constraint(
    model.revenue[0] >= 3000  # Minimum Q1 revenue
)
```

### Custom Objective Functions

```python
custom_obj = cp.Maximize(
    0.6 * cp.sum(model.net_income) +
    0.4 * cp.sum(model.free_cash_flow)
)
model.set_objective(ObjectiveType.CUSTOM, custom_objective=custom_obj)
```

### Adding New Products/Divisions

Modify the parameters in `MacBookParameters` or `HRParameters`:

```python
params = MacBookParameters(
    num_products=4,
    product_names=["Air M3", "Pro 14", "Pro 16", "Ultra"],
    # ... add corresponding prices, costs, etc.
)
```

## Troubleshooting

### Solver Errors

If you encounter `SolverError`, try:

1. Reducing parameter ranges
2. Relaxing tight constraints
3. Checking for infeasible constraint combinations

### Performance Issues

For slow solving:

1. Reduce planning horizon (`num_periods`)
2. Simplify constraint formulations
3. Use a different solver: `model.solve(solver=cp.SCS)`

### Import Errors

Ensure all paths are correct:

```python
sys.path.append('src/models')
sys.path.append('src/visualization')
```

## Learning Resources

### Inspiration & Philosophy

- [**Tobias Lütke on Building Shopify OS** (David Senra Podcast)](https://youtu.be/ZSM2uFnJ5bs?t=1614) - The inspiration for this project
- [Shopify Engineering Blog](https://shopify.engineering/) - How Shopify approaches technical decision-making

### Convex Optimization

- [CVXPY Documentation](https://www.cvxpy.org/)
- [Boyd & Vandenberghe: Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)
- [DCP Tutorial](https://dcp.stanford.edu/)

### Financial Modeling

- Corporate Finance textbooks (Brealey, Myers, Allen)
- Financial statement analysis guides
- Workforce planning best practices
- Operations research applications

### marimo

- [marimo Documentation](https://docs.marimo.io/)
- [marimo GitHub](https://github.com/marimo-team/marimo)

## Contributing

This is an educational project. Feel free to:

- Add new models
- Improve visualizations
- Add sensitivity analysis features
- Extend to longer planning horizons

## License

Educational use - adapt as needed for your own projects.

## Sharing & Collaboration

### Public Demo

The notebook is published at: **https://static.marimo.app/static/macbook-cvxpy-pmcl**

Anyone can access this URL to interact with the models without any installation.

### Publishing Your Own Version

If you modify the notebook and want to share it:

```bash
# Option 1: Publish to marimo cloud
uv run marimo publish financial_models_notebook.py

# Option 2: Export as standalone WASM HTML
uv run marimo export html-wasm financial_models_notebook.py -o my-notebook.html
```

## Contact

For questions or improvements, create an issue or submit a pull request.

---

**Built with ❤️ using marimo and CVXPY**

**Live Demo:** https://static.marimo.app/static/macbook-cvxpy-pmcl
