"""
pages/issue_groups.py
----------------------
Duplicate Issue Groups page for CivicSignal AI.

Exposes: show_page()

Shows all complaint groups, sorted by report count.
Each group expands to show its member complaints.
"""

import sys
import os

import streamlit as st
import pandas as pd

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from database import get_all_groups, get_all_complaints
from ml.department_classifier import DEPARTMENTS

_DEPT_OPTIONS = ['All'] + DEPARTMENTS
_URG_OPTIONS  = ['All', 'High', 'Medium', 'Low']


def _urgency_badge_html(urgency: str) -> str:
    css = {'High': 'badge-high', 'Medium': 'badge-medium', 'Low': 'badge-low'}.get(urgency, 'badge-low')
    return f'<span class="{css}">{urgency}</span>'


def _status_badge_html(status: str) -> str:
    css = {
        'Pending': 'badge-pending',
        'In Progress': 'badge-inprogress',
        'Resolved': 'badge-resolved',
    }.get(status, 'badge-pending')
    return f'<span class="{css}">{status}</span>'


def show_page():
    st.header("🔗 Duplicate Issue Groups")
    st.markdown(
        "Each group represents a common civic problem reported by multiple citizens. "
        "Groups with more reports indicate higher community impact."
    )

    # ── Filters ────────────────────────────────────────────────────────────────
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        dept_filter = st.selectbox("Filter by Department", _DEPT_OPTIONS)
    with f_col2:
        urg_filter = st.selectbox("Filter by Urgency", _URG_OPTIONS)

    # ── Fetch data ─────────────────────────────────────────────────────────────
    groups_df = get_all_groups()
    all_complaints_df = get_all_complaints()

    if groups_df.empty:
        st.info("No issue groups yet. Submit a complaint to create the first group!")
        return

    # Apply filters
    if dept_filter != 'All':
        groups_df = groups_df[groups_df['department'] == dept_filter]
    if urg_filter != 'All':
        groups_df = groups_df[groups_df['urgency'] == urg_filter]

    # Sort by total_reports descending
    groups_df = groups_df.sort_values('total_reports', ascending=False)

    st.markdown(f"**{len(groups_df)} issue group(s) found.**")
    st.markdown("---")

    if groups_df.empty:
        st.info("No groups match the selected filters.")
        return

    # ── Group cards ────────────────────────────────────────────────────────────
    for _, group in groups_df.iterrows():
        gid           = group.get('group_id', 'N/A')
        issue_title   = group.get('issue_title', 'Unknown Issue')
        total_reports = int(group.get('total_reports', 1))
        urgency       = group.get('urgency', 'Low')
        status        = group.get('status', 'Pending')
        location      = group.get('location', 'N/A')
        department    = group.get('department', 'N/A')
        created_at    = group.get('created_at', 'N/A')

        icon = "🔴" if urgency == 'High' else ("🟡" if urgency == 'Medium' else "🟢")
        label = f"{icon} {issue_title} — {total_reports} report{'s' if total_reports != 1 else ''}"

        with st.expander(label, expanded=False):
            meta_col1, meta_col2 = st.columns(2)

            with meta_col1:
                st.markdown(f"**Group ID:** `{gid}`")
                st.markdown(f"**Location:** {location}")
                st.markdown(f"**Department:** {department}")

            with meta_col2:
                st.markdown(
                    f"**Urgency:** {_urgency_badge_html(urgency)}",
                    unsafe_allow_html=True
                )
                st.markdown(
                    f"**Status:** {_status_badge_html(status)}",
                    unsafe_allow_html=True
                )
                st.markdown(f"**First Reported:** {created_at}")

            # Member complaints
            if not all_complaints_df.empty and 'group_id' in all_complaints_df.columns:
                members = all_complaints_df[all_complaints_df['group_id'] == gid].copy()
            else:
                members = pd.DataFrame()

            st.markdown(f"#### 👥 {len(members)} Citizen Report(s)")

            if members.empty:
                st.markdown("*No individual complaints linked yet.*")
            else:
                for _, m in members.iterrows():
                    sim = m.get('similarity_score', 0.0)
                    sim_str = f" *(similarity: {float(sim):.0%})*" if sim and float(sim) > 0 else " *(original report)*"
                    st.markdown(
                        f"- **{m.get('complaint_id', 'N/A')}** — "
                        f"{m.get('citizen_name', 'N/A')} · "
                        f"{m.get('created_at', 'N/A')}"
                        f"{sim_str}"
                    )
