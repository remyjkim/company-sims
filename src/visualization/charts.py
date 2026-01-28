# ABOUTME: Reusable chart generation functions for financial model visualizations
# ABOUTME: Provides plotly-based charts for MacBook and Workforce models

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Any


# =============================================================================
# MacBook Model Visualizations
# =============================================================================

def create_production_sales_charts(results: Dict[str, Any],
                                   product_names: List[str]) -> tuple:
    """
    Create production and sales comparison charts.

    Args:
        results: Model results dictionary from get_results()
        product_names: List of product names

    Returns:
        (production_chart, sales_chart) tuple of plotly figures
    """
    quarters = ['Q1', 'Q2', 'Q3', 'Q4']
    T = len(quarters)

    # Prepare data
    production_data = []
    for i, product in enumerate(product_names):
        for j, quarter in enumerate(quarters):
            production_data.append({
                'Product': product,
                'Quarter': quarter,
                'Units': results['production'][i, j] / 1000,
                'Sales': results['sales'][i, j] / 1000,
            })

    df = pd.DataFrame(production_data)

    # Production chart
    production_chart = px.bar(
        df,
        x='Quarter',
        y='Units',
        color='Product',
        title='📦 Production Plan by Product (Units in Thousands)',
        labels={'Units': 'Units (K)'},
        barmode='group',
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    production_chart.update_layout(height=400, hovermode='x unified')

    # Sales chart
    sales_chart = px.bar(
        df,
        x='Quarter',
        y='Sales',
        color='Product',
        title='💰 Sales Volume by Product (Units in Thousands)',
        labels={'Sales': 'Units (K)'},
        barmode='group',
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    sales_chart.update_layout(height=400, hovermode='x unified')

    return production_chart, sales_chart


def create_income_statement_chart(results: Dict[str, Any]) -> go.Figure:
    """
    Create income statement visualization with revenue, gross profit, and net income.

    Args:
        results: Model results dictionary

    Returns:
        Plotly figure with income statement data
    """
    quarters = ['Q1', 'Q2', 'Q3', 'Q4']

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Revenue & Gross Profit', 'Net Income'),
        vertical_spacing=0.15
    )

    fig.add_trace(
        {
            'x': quarters,
            'y': results['revenue'],
            'name': 'Revenue',
            'type': 'bar',
            'marker': {'color': '#3498db'}
        },
        row=1, col=1
    )

    fig.add_trace(
        {
            'x': quarters,
            'y': results['gross_profit'],
            'name': 'Gross Profit',
            'type': 'bar',
            'marker': {'color': '#2ecc71'}
        },
        row=1, col=1
    )

    fig.add_trace(
        {
            'x': quarters,
            'y': results['net_income'],
            'name': 'Net Income',
            'type': 'bar',
            'marker': {'color': '#27ae60'}
        },
        row=2, col=1
    )

    fig.update_layout(
        height=600,
        title_text='💵 Income Statement',
        showlegend=True,
        hovermode='x unified'
    )

    fig.update_yaxes(title_text="$M", row=1, col=1)
    fig.update_yaxes(title_text="$M", row=2, col=1)

    return fig


def create_balance_sheet_chart(results: Dict[str, Any]) -> go.Figure:
    """
    Create balance sheet evolution chart.

    Args:
        results: Model results dictionary

    Returns:
        Plotly figure with balance sheet trends
    """
    quarters = ['Q1', 'Q2', 'Q3', 'Q4']

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Assets', 'Liabilities & Equity'),
        vertical_spacing=0.15
    )

    # Assets
    fig.add_trace(
        {
            'x': quarters,
            'y': results['cash'],
            'name': 'Cash',
            'type': 'scatter',
            'mode': 'lines+markers',
            'line': {'color': '#3498db', 'width': 3}
        },
        row=1, col=1
    )

    fig.add_trace(
        {
            'x': quarters,
            'y': results['ppe'],
            'name': 'PP&E',
            'type': 'scatter',
            'mode': 'lines+markers',
            'line': {'color': '#9b59b6', 'width': 3}
        },
        row=1, col=1
    )

    # Liabilities & Equity
    fig.add_trace(
        {
            'x': quarters,
            'y': results['debt'],
            'name': 'Debt',
            'type': 'scatter',
            'mode': 'lines+markers',
            'line': {'color': '#e74c3c', 'width': 3}
        },
        row=2, col=1
    )

    fig.add_trace(
        {
            'x': quarters,
            'y': results['total_equity'],
            'name': 'Total Equity',
            'type': 'scatter',
            'mode': 'lines+markers',
            'line': {'color': '#2ecc71', 'width': 3}
        },
        row=2, col=1
    )

    fig.update_layout(
        height=600,
        title_text='📊 Balance Sheet Evolution',
        showlegend=True,
        hovermode='x unified'
    )

    fig.update_yaxes(title_text="$M", row=1, col=1)
    fig.update_yaxes(title_text="$M", row=2, col=1)

    return fig


def create_cashflow_chart(results: Dict[str, Any]) -> go.Figure:
    """
    Create cash flow statement visualization.

    Args:
        results: Model results dictionary

    Returns:
        Plotly figure with cash flow components
    """
    quarters = ['Q1', 'Q2', 'Q3', 'Q4']

    fig = make_subplots(
        rows=1, cols=1,
        subplot_titles=('Cash Flow Components',)
    )

    fig.add_trace({
        'x': quarters,
        'y': results['operating_cash_flow'],
        'name': 'Operating CF',
        'type': 'bar',
        'marker': {'color': '#2ecc71'}
    })

    fig.add_trace({
        'x': quarters,
        'y': results['investing_cash_flow'],
        'name': 'Investing CF',
        'type': 'bar',
        'marker': {'color': '#e74c3c'}
    })

    fig.add_trace({
        'x': quarters,
        'y': results['financing_cash_flow'],
        'name': 'Financing CF',
        'type': 'bar',
        'marker': {'color': '#3498db'}
    })

    fig.add_trace({
        'x': quarters,
        'y': results['free_cash_flow'],
        'name': 'Free Cash Flow',
        'type': 'scatter',
        'mode': 'lines+markers',
        'line': {'color': '#f39c12', 'width': 4},
        'marker': {'size': 10}
    })

    fig.update_layout(
        height=500,
        title_text='💸 Cash Flow Statement',
        showlegend=True,
        hovermode='x unified',
        barmode='relative'
    )

    fig.update_yaxes(title_text="$M")

    return fig


def calculate_macbook_kpis(results: Dict[str, Any]) -> Dict[str, float]:
    """
    Calculate key performance indicators from MacBook model results.

    Args:
        results: Model results dictionary

    Returns:
        Dictionary of KPI names and values
    """
    total_revenue = np.sum(results['revenue'])
    total_net_income = np.sum(results['net_income'])
    total_fcf = np.sum(results['free_cash_flow'])
    avg_assets = np.mean(results['total_assets'])

    return {
        'total_revenue': total_revenue,
        'total_net_income': total_net_income,
        'total_fcf': total_fcf,
        'avg_assets': avg_assets,
        'net_margin': 100 * total_net_income / total_revenue,
        'roa': 100 * 4 * total_net_income / (4 * avg_assets),
        'final_debt_equity': results['debt'][-1] / results['total_equity'][-1],
    }


# =============================================================================
# Workforce Model Visualizations
# =============================================================================

def create_headcount_by_division_chart(results: Dict[str, Any],
                                      division_names: List[str]) -> go.Figure:
    """
    Create stacked bar chart of headcount by division.

    Args:
        results: Workforce model results dictionary
        division_names: List of division names

    Returns:
        Plotly figure
    """
    quarters = ['Q1', 'Q2', 'Q3', 'Q4']

    data = []
    for i, division in enumerate(division_names):
        for j, quarter in enumerate(quarters):
            data.append({
                'Division': division,
                'Quarter': quarter,
                'Headcount': results['total_by_division'][i, j],
            })

    df = pd.DataFrame(data)

    fig = px.bar(
        df,
        x='Quarter',
        y='Headcount',
        color='Division',
        title='👥 Headcount by Division',
        labels={'Headcount': 'Headcount'},
        barmode='stack',
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig.update_layout(height=500, hovermode='x unified')

    return fig


def create_headcount_by_level_chart(results: Dict[str, Any],
                                    level_names: List[str]) -> go.Figure:
    """
    Create stacked bar chart of headcount by level.

    Args:
        results: Workforce model results dictionary
        level_names: List of level names

    Returns:
        Plotly figure
    """
    quarters = ['Q1', 'Q2', 'Q3', 'Q4']

    data = []
    for i, level in enumerate(level_names):
        for j, quarter in enumerate(quarters):
            data.append({
                'Level': level,
                'Quarter': quarter,
                'Headcount': results['total_by_level'][i, j],
            })

    df = pd.DataFrame(data)

    fig = px.bar(
        df,
        x='Quarter',
        y='Headcount',
        color='Level',
        title='📊 Headcount by Level',
        labels={'Headcount': 'Headcount'},
        barmode='stack',
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig.update_layout(height=500, hovermode='x unified')

    return fig


def create_hiring_plan_chart(results: Dict[str, Any]) -> go.Figure:
    """
    Create hiring plan visualization.

    Args:
        results: Workforce model results dictionary

    Returns:
        Plotly figure
    """
    hiring_by_quarter = [
        np.sum(results['hires'][:, :, t])
        for t in range(4)
    ]

    df = pd.DataFrame({
        'Quarter': ['Q1', 'Q2', 'Q3', 'Q4'],
        'Hires': hiring_by_quarter
    })

    fig = px.bar(
        df,
        x='Quarter',
        y='Hires',
        title='📈 Hiring Plan',
        labels={'Hires': 'Number of Hires'},
        color='Hires',
        color_continuous_scale='Blues'
    )
    fig.update_layout(height=400, showlegend=False)

    return fig


def create_hr_cost_chart(results: Dict[str, Any]) -> go.Figure:
    """
    Create HR cost breakdown chart.

    Args:
        results: Workforce model results dictionary

    Returns:
        Plotly figure with cost components
    """
    quarters = ['Q1', 'Q2', 'Q3', 'Q4']

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Cost Components', 'Total HR Cost'),
        vertical_spacing=0.15
    )

    fig.add_trace({
        'x': quarters,
        'y': np.sum(results['salary_cost'], axis=0),
        'name': 'Salary + Burden',
        'type': 'bar',
        'marker': {'color': '#3498db'}
    }, row=1, col=1)

    fig.add_trace({
        'x': quarters,
        'y': np.sum(results['equity_cost'], axis=0),
        'name': 'Equity Comp',
        'type': 'bar',
        'marker': {'color': '#9b59b6'}
    }, row=1, col=1)

    fig.add_trace({
        'x': quarters,
        'y': results['total_hiring_cost'],
        'name': 'Hiring Costs',
        'type': 'bar',
        'marker': {'color': '#e74c3c'}
    }, row=1, col=1)

    fig.add_trace({
        'x': quarters,
        'y': results['total_hr_cost'],
        'name': 'Total HR Cost',
        'type': 'scatter',
        'mode': 'lines+markers',
        'line': {'color': '#27ae60', 'width': 4},
        'marker': {'size': 10}
    }, row=2, col=1)

    fig.update_layout(
        height=600,
        title_text='💰 HR Cost Analysis',
        showlegend=True,
        hovermode='x unified',
        barmode='stack'
    )

    fig.update_yaxes(title_text="$M", row=1, col=1)
    fig.update_yaxes(title_text="$M", row=2, col=1)

    return fig


def create_productivity_chart(results: Dict[str, Any]) -> go.Figure:
    """
    Create productivity and revenue contribution chart.

    Args:
        results: Workforce model results dictionary

    Returns:
        Plotly figure with dual y-axes
    """
    quarters = ['Q1', 'Q2', 'Q3', 'Q4']

    fig = make_subplots(
        rows=1, cols=1,
        subplot_titles=('Productivity & Revenue',),
        specs=[[{"secondary_y": True}]]
    )

    fig.add_trace({
        'x': quarters,
        'y': results['effective_productivity'],
        'name': 'Effective Productivity',
        'type': 'bar',
        'marker': {'color': '#2ecc71'},
    }, secondary_y=False)

    fig.add_trace({
        'x': quarters,
        'y': results['revenue_contribution'],
        'name': 'Revenue Contribution',
        'type': 'scatter',
        'mode': 'lines+markers',
        'line': {'color': '#f39c12', 'width': 4},
        'marker': {'size': 10},
    }, secondary_y=True)

    fig.update_layout(
        height=500,
        title_text='📊 Productivity & Revenue Impact',
        showlegend=True,
        hovermode='x unified'
    )

    fig.update_yaxes(title_text='Productivity Score', secondary_y=False)
    fig.update_yaxes(title_text='Revenue ($M)', secondary_y=True)

    return fig


def calculate_workforce_kpis(results: Dict[str, Any],
                            opening_headcount: np.ndarray) -> Dict[str, float]:
    """
    Calculate key workforce KPIs.

    Args:
        results: Workforce model results dictionary
        opening_headcount: Opening headcount matrix

    Returns:
        Dictionary of KPI names and values
    """
    annual_hr_cost = np.sum(results['total_hr_cost'])
    annual_revenue = np.sum(results['revenue_contribution'])
    avg_headcount = np.mean(results['total_headcount'])
    total_hires = np.sum(results['hires'])
    opening_hc = np.sum(opening_headcount)

    return {
        'annual_hr_cost': annual_hr_cost,
        'annual_revenue': annual_revenue,
        'avg_headcount': avg_headcount,
        'total_hires': total_hires,
        'hr_roi': annual_revenue / annual_hr_cost,
        'cost_per_employee': annual_hr_cost * 1000 / (avg_headcount * 4),
        'final_eng_ratio': (
            results['total_by_division'][0, -1] /
            results['total_headcount'][-1]
        ),
        'net_headcount_change': results['total_headcount'][-1] - opening_hc,
    }
