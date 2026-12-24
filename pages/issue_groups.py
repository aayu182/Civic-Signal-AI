"""
pages/issue_groups.py
----------------------
Issue Groups page for CivicSignal AI.

Exposes: show_page()

Tab 1 – Issue Category Groups: semantic grouping by complaint type.
Tab 2 – Duplicate Incident Groups: existing group-card display.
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
from ml.semantic_grouping import IssueCategoryGrouper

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


def _show_category_groups_tab():
    """Render the Issue Category Groups tab."""
    st.subheader("🗂 Issue Category Groups")
    st.markdown(
        "Complaints are grouped by the type of civic problem they describe, "
        "regardless of location."
    )

    # Reuse a cached grouper if available, otherwise build one
    if 'category_grouper' not in st.session_state:
        with st.spinner("Loading semantic model…"):
            st.session_state['category_grouper'] = IssueCategoryGrouper()
    grouper = st.session_state['category_grouper']

    complaints_df = get_all_complaints()

    if complaints_df is None or complaints_df.empty:
        st.info("No complaints found. Submit a complaint to populate the categories.")
        return

    category_counts = grouper.get_all_category_counts(complaints_df)

    # Sort by count descending, drop zero-count categories
    sorted_categories = sorted(
        ((cat, cnt) for cat, cnt in category_counts.items() if cnt > 0),
        key=lambda x: x[1],
        reverse=True,
    )

    if not sorted_categories:
        st.info("No complaints have been categorised yet.")
        return

    st.markdown(f"**{len(sorted_categories)} active category group(s).**")
    st.markdown("---")

    # Determine which column holds the complaint description
    desc_col = None
    for candidate in ('description', 'complaint_description', 'details', 'text'):
        if candidate in complaints_df.columns:
            desc_col = candidate
            break

    # Determine which column holds the complaint category
    cat_col = 'category' if 'category' in complaints_df.columns else None

    for cat_name, count in sorted_categories:
        with st.container():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"### {cat_name}")
            with col2:
                st.metric("Reports", count)

            # Pick the first complaint description in this category
            sample_text = None
            if desc_col is not None:
                if cat_col is not None:
                    subset = complaints_df[complaints_df[cat_col] == cat_name]
                else:
                    # Classify on-the-fly to find a sample
                    subset = complaints_df[
                        complaints_df[desc_col].apply(
                            lambda t: grouper.classify_category(str(t))[0] == cat_name
                        )
                    ]
                if not subset.empty:
                    sample_text = str(subset.iloc[0][desc_col])

            if sample_text:
                st.markdown(f'*Sample complaint:* \u201c{sample_text}\u201d')
            else:
                st.markdown("*No complaint description available.*")

            st.markdown("---")


def _show_duplicate_groups_tab():
    """Render the Duplicate Incident Groups tab (unchanged logic)."""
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


def show_page():
    tab_category, tab_duplicate = st.tabs([
        "🗂 Issue Category Groups",
        "🔁 Duplicate Incident Groups",
    ])

    with tab_category:
        _show_category_groups_tab()

    with tab_duplicate:
        _show_duplicate_groups_tab()
