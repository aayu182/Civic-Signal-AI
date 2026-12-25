"""
pages/analytics.py
-------------------
Analytics & Visualisation page for CivicSignal AI.

Exposes: show_page()

Charts (all Plotly)
-------------------
1. Grouped bar: complaints by department × urgency
2. Pie: complaints by status
3. Line: daily complaint trend (last 30 days)
4. Stacked bar: complaints by location × department
5. Horizontal bar: top 10 issue groups by total_reports
6. Summary table: top duplicate groups
"""

import sys
import os
from datetime import datetime, timedelta

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from database import get_all_complaints, get_all_groups, get_category_group_stats
from ml.semantic_grouping import ISSUE_CATEGORIES

PLOTLY_TEMPLATE = "plotly_white"
PRIMARY_COLOR   = "#1E3A5F"
ACCENT_COLOR    = "#2E86AB"

URGENCY_COLORS = {
    'Critical': '#7C0000',
    'CRITICAL': '#7C0000',
    'High':     '#DC2626',
    'HIGH':     '#DC2626',
    'Medium':   '#D97706',
    'MEDIUM':   '#D97706',
    'Low':      '#16A34A',
    'LOW':      '#16A34A',
}

STATUS_COLORS = {
    'Pending':     '#6B7280',
    'In Progress': '#2563EB',
    'Resolved':    '#16A34A',
}


def _safe_to_datetime(series: pd.Series) -> pd.Series:
    """Convert a column to datetime, coercing errors to NaT."""
    return pd.to_datetime(series, errors='coerce')


def show_page():
    st.header("📊 Analytics & Insights")

    # ── Load data ──────────────────────────────────────────────────────────────
    complaints_df = get_all_complaints()
    groups_df     = get_all_groups()

    if complaints_df.empty:
        st.info(
            "No complaint data available yet. "
            "Submit some complaints to see analytics here."
        )
        return

    # Parse timestamps
    complaints_df['created_at'] = _safe_to_datetime(complaints_df['created_at'])
    complaints_df = complaints_df.dropna(subset=['created_at'])

    # ── Date range filter ──────────────────────────────────────────────────────
    st.markdown("### 📅 Date Range Filter")
    min_date = complaints_df['created_at'].min().date()
    max_date = complaints_df['created_at'].max().date()

    date_col1, date_col2 = st.columns(2)
    with date_col1:
        start_date = st.date_input("From", value=min_date, min_value=min_date, max_value=max_date)
    with date_col2:
        end_date = st.date_input("To", value=max_date, min_value=min_date, max_value=max_date)

    # Apply date filter
    mask = (
        (complaints_df['created_at'].dt.date >= start_date) &
        (complaints_df['created_at'].dt.date <= end_date)
    )
    filtered = complaints_df[mask].copy()

    if filtered.empty:
        st.warning("No complaints found in the selected date range.")
        return

    st.markdown(f"Showing **{len(filtered)}** complaints from {start_date} to {end_date}.")
    st.markdown("---")

    # ── Row 1: Department × Urgency | Status pie ───────────────────────────────
    st.markdown("### 🏢 Department & Status Overview")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        dept_urg = (
            filtered.groupby(['department', 'urgency'])
            .size()
            .reset_index(name='count')
        )
        if not dept_urg.empty:
            fig1 = px.bar(
                dept_urg,
                x='department',
                y='count',
                color='urgency',
                color_discrete_map=URGENCY_COLORS,
                barmode='group',
                title='Complaints by Department & Urgency',
                labels={'department': 'Department', 'count': 'Complaints', 'urgency': 'Urgency'},
                template=PLOTLY_TEMPLATE,
            )
            fig1.update_layout(
                xaxis_tickangle=-30,
                legend_title='Urgency',
                margin=dict(t=50, b=80),
            )
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.info("Not enough data for this chart.")

    with chart_col2:
        status_counts = filtered['status'].value_counts().reset_index()
        status_counts.columns = ['status', 'count']
        if not status_counts.empty:
            fig2 = px.pie(
                status_counts,
                names='status',
                values='count',
                title='Complaints by Status',
                color='status',
                color_discrete_map=STATUS_COLORS,
                template=PLOTLY_TEMPLATE,
                hole=0.4,
            )
            fig2.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Not enough data for this chart.")

    # ── Row 2: Daily trend | Location × Dept ──────────────────────────────────
    st.markdown("### 📈 Trends & Location Breakdown")
    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        # Daily count over selected range (capped at 30 days for readability)
        daily = (
            filtered.set_index('created_at')
            .resample('D')['complaint_id']
            .count()
            .reset_index()
        )
        daily.columns = ['date', 'count']
        if len(daily) > 30:
            daily = daily.tail(30)
        if not daily.empty:
            fig3 = px.line(
                daily,
                x='date',
                y='count',
                title='Daily Complaint Trend',
                labels={'date': 'Date', 'count': 'Complaints'},
                template=PLOTLY_TEMPLATE,
                markers=True,
                color_discrete_sequence=[ACCENT_COLOR],
            )
            fig3.update_layout(margin=dict(t=50))
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Not enough data for trend chart.")

    with chart_col4:
        loc_dept = (
            filtered.groupby(['location', 'department'])
            .size()
            .reset_index(name='count')
        )
        if not loc_dept.empty:
            fig4 = px.bar(
                loc_dept,
                x='location',
                y='count',
                color='department',
                barmode='stack',
                title='Complaints by Location & Department',
                labels={'location': 'Location', 'count': 'Complaints', 'department': 'Department'},
                template=PLOTLY_TEMPLATE,
            )
            fig4.update_layout(
                xaxis_tickangle=-30,
                legend_title='Department',
                margin=dict(t=50, b=80),
            )
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("Not enough data for this chart.")

    # ── Row 3: Top 10 issue groups ─────────────────────────────────────────────
    st.markdown("### 🏆 Most Reported Issue Groups")

    if not groups_df.empty:
        top_groups = groups_df.nlargest(10, 'total_reports')
        fig5 = px.bar(
            top_groups,
            x='total_reports',
            y='issue_title',
            orientation='h',
            title='Top 10 Issue Groups by Report Count',
            labels={'total_reports': 'Reports', 'issue_title': 'Issue'},
            color='urgency',
            color_discrete_map=URGENCY_COLORS,
            template=PLOTLY_TEMPLATE,
        )
        fig5.update_layout(
            yaxis=dict(autorange='reversed'),
            margin=dict(t=50, l=200),
            legend_title='Urgency',
        )
        st.plotly_chart(fig5, use_container_width=True)
    else:
        st.info("No issue groups to display yet.")

    # ── Summary table ──────────────────────────────────────────────────────────
    st.markdown("### 📋 Duplicate Group Summary")

    if not groups_df.empty:
        display_cols = ['group_id', 'issue_title', 'location', 'department', 'total_reports', 'urgency', 'status']
        available_cols = [c for c in display_cols if c in groups_df.columns]
        summary = groups_df[available_cols].copy()
        summary = summary.sort_values('total_reports', ascending=False)
        st.dataframe(summary, use_container_width=True, hide_index=True)
    else:
        st.info("No groups to display.")

    # ── Urgency distribution ───────────────────────────────────────────────────
    st.markdown("### ⚠️ Urgency Distribution")

    # Ensure all 4 urgency levels are represented even if count is 0
    ALL_URGENCY_LEVELS = ['Critical', 'High', 'Medium', 'Low']
    urg_raw = filtered['urgency'].value_counts()
    # Build a complete series so absent levels show as 0
    urg_series = urg_raw.reindex(ALL_URGENCY_LEVELS, fill_value=0)
    urg_counts = urg_series.reset_index()
    urg_counts.columns = ['urgency', 'count']

    fig6 = px.bar(
        urg_counts,
        x='urgency',
        y='count',
        color='urgency',
        color_discrete_map=URGENCY_COLORS,
        title='Complaints by Urgency Level (Critical / High / Medium / Low)',
        labels={'urgency': 'Urgency', 'count': 'Count'},
        template=PLOTLY_TEMPLATE,
        category_orders={'urgency': ALL_URGENCY_LEVELS},
    )
    fig6.update_layout(showlegend=False, margin=dict(t=50))
    st.plotly_chart(fig6, use_container_width=True)

    # ── Category distribution ──────────────────────────────────────────────────
    st.markdown("### 🗂️ Category Distribution")

    # Use the grouper's real category keys so stored categories always match
    # the chart labels (an earlier hardcoded list used mismatched names).
    ALL_CATEGORIES = list(ISSUE_CATEGORIES.keys())

    cat_stats = get_category_group_stats()
    # Merge live counts with the full label list so all 8 categories appear
    cat_counts_map = {cat: cat_stats.get(cat, 0) for cat in ALL_CATEGORIES}
    # Also include any extra categories stored in DB that are not in the fixed list
    for cat, cnt in cat_stats.items():
        if cat not in cat_counts_map:
            cat_counts_map[cat] = cnt

    cat_df = pd.DataFrame(
        list(cat_counts_map.items()),
        columns=['category', 'count']
    )

    if cat_df['count'].sum() == 0:
        st.info(
            "No category data yet — categories will appear here as complaints are submitted."
        )
        # Still render the empty chart so the labels are visible
        fig7 = px.bar(
            cat_df,
            x='category',
            y='count',
            title='Complaints by Category',
            labels={'category': 'Category', 'count': 'Count'},
            template=PLOTLY_TEMPLATE,
            color_discrete_sequence=[ACCENT_COLOR],
        )
        fig7.update_layout(xaxis_tickangle=-30, margin=dict(t=50, b=100))
        st.plotly_chart(fig7, use_container_width=True)
    else:
        fig7 = px.pie(
            cat_df,
            names='category',
            values='count',
            title='Complaints by Category',
            template=PLOTLY_TEMPLATE,
            hole=0.35,
        )
        fig7.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig7, use_container_width=True)

