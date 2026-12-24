"""
pages/all_complaints.py
------------------------
All Complaints management page for CivicSignal AI.

Exposes: show_page()

Features
--------
- Full-text search across complaint_id, title, description, citizen_name.
- Filter by category, department, urgency, status.
- Sort by Date, Urgency, or Reports count.
- Expandable rows showing full complaint details + inline status update.
- urgency_explanation shown as collapsible expander when available.
"""

import sys
import os

import streamlit as st

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from database import (
    search_complaints, update_complaint_status,
    get_pending_review_complaints, update_duplicate_status, update_group_count,
    get_category_group_stats,
)
from ml.department_classifier import DEPARTMENTS

URGENCY_OPTIONS = ['All', 'Critical', 'High', 'Medium', 'Low']
STATUS_OPTIONS  = ['All', 'Pending', 'In Progress', 'Resolved']

_DEPT_OPTIONS = ['All'] + DEPARTMENTS

_URGENCY_ORDER = {'Critical': 0, 'High': 1, 'Medium': 2, 'Low': 3}


def _urgency_badge_html(urgency: str) -> str:
    css = {
        'Critical': 'badge-critical',
        'High': 'badge-high',
        'Medium': 'badge-medium',
        'Low': 'badge-low',
    }.get(urgency, 'badge-low')
    return f'<span class="{css}">{urgency}</span>'


def _status_badge_html(status: str) -> str:
    css = {
        'Pending': 'badge-pending',
        'In Progress': 'badge-inprogress',
        'Resolved': 'badge-resolved',
    }.get(status, 'badge-pending')
    return f'<span class="{css}">{status}</span>'


def show_page():
    st.header("📋 All Complaints")

    # ── Category options (live from DB) ───────────────────────────────────────
    cat_stats = get_category_group_stats()
    _cat_options = ['All'] + list(cat_stats.keys())

    # ── Search & filter bar ────────────────────────────────────────────────────
    st.markdown("### 🔍 Search & Filter")
    search_col, dept_col, cat_col, urg_col, stat_col = st.columns([3, 2, 2, 1.5, 1.5])

    with search_col:
        query = st.text_input(
            "Search",
            placeholder="Search by ID, title, description or name…",
            label_visibility="collapsed"
        )
    with dept_col:
        dept_filter = st.selectbox("Department", _DEPT_OPTIONS, label_visibility="collapsed")
    with cat_col:
        cat_filter = st.selectbox("Category", _cat_options, label_visibility="collapsed")
    with urg_col:
        urg_filter = st.selectbox("Urgency", URGENCY_OPTIONS, label_visibility="collapsed")
    with stat_col:
        stat_filter = st.selectbox("Status", STATUS_OPTIONS, label_visibility="collapsed")

    # ── Sort options ───────────────────────────────────────────────────────────
    sort_col, _ = st.columns([2, 6])
    with sort_col:
        sort_by = st.selectbox(
            "Sort by",
            options=["Date (newest first)", "Urgency (Critical first)", "Reports count"],
            index=0,
            key="sort_by_select"
        )

    # Fetch filtered complaints
    df = search_complaints(
        query=query,
        department=dept_filter if dept_filter != 'All' else '',
        urgency=urg_filter if urg_filter != 'All' else '',
        status=stat_filter if stat_filter != 'All' else '',
    )

    # Apply category filter client-side (search_complaints doesn't support it)
    if cat_filter != 'All' and 'category' in df.columns:
        df = df[df['category'] == cat_filter]

    # ── Apply sort ─────────────────────────────────────────────────────────────
    if not df.empty:
        if sort_by == "Urgency (Critical first)":
            df = df.copy()
            df['_urgency_rank'] = df['urgency'].map(
                lambda u: _URGENCY_ORDER.get(u, 99)
            )
            df = df.sort_values('_urgency_rank').drop(columns=['_urgency_rank'])
        elif sort_by == "Reports count":
            if 'total_reports' in df.columns:
                df = df.sort_values('total_reports', ascending=False)
            # fall back to created_at if total_reports not present
        # default "Date (newest first)" — search_complaints already returns DESC

    st.markdown(f"**{len(df)} complaint(s) found.**")
    st.markdown("---")

    if df.empty:
        st.info("No complaints found matching your search criteria.")
        return

    # ── Complaint list ─────────────────────────────────────────────────────────
    for _, row in df.iterrows():
        cid   = row.get('complaint_id', 'N/A')
        title = row.get('title', 'Untitled')
        urgency = row.get('urgency', 'Low')
        status  = row.get('status', 'Pending')

        label = f"{cid} — {title}"

        with st.expander(label, expanded=False):
            left, right = st.columns([2, 1])

            with left:
                st.markdown(f"**Citizen:** {row.get('citizen_name', 'N/A')}")
                st.markdown(f"**Location:** {row.get('location', 'N/A')}")
                st.markdown(f"**Category:** {row.get('category', 'N/A')}")
                st.markdown(f"**Department:** {row.get('department', 'N/A')}")
                st.markdown(
                    f"**Urgency:** {_urgency_badge_html(urgency)}",
                    unsafe_allow_html=True
                )
                st.markdown(
                    f"**Status:** {_status_badge_html(status)}",
                    unsafe_allow_html=True
                )
                st.markdown(f"**Group ID:** `{row.get('group_id', 'N/A')}`")
                sim = row.get('similarity_score', 0.0)
                if sim and float(sim) > 0:
                    st.markdown(f"**Similarity Score:** {float(sim):.0%}")
                st.markdown(f"**Submitted:** {row.get('created_at', 'N/A')}")
                st.markdown("**Description:**")
                st.markdown(
                    f"> {row.get('description', 'N/A')}",
                )

                # Urgency explanation — show only if column exists and value is non-empty
                if 'urgency_explanation' in df.columns:
                    explanation = row.get('urgency_explanation')
                    if explanation and str(explanation).strip():
                        with st.expander("💡 Why this urgency level?", expanded=False):
                            st.markdown(str(explanation))

            with right:
                st.markdown("#### ✏️ Update Status")
                new_status_key = f"status_sel_{cid}"
                new_status = st.selectbox(
                    "New Status",
                    options=['Pending', 'In Progress', 'Resolved'],
                    index=['Pending', 'In Progress', 'Resolved'].index(status)
                        if status in ['Pending', 'In Progress', 'Resolved'] else 0,
                    key=new_status_key,
                    label_visibility="collapsed"
                )
                if st.button("Update Status", key=f"update_{cid}"):
                    update_complaint_status(cid, new_status)
                    st.success(f"Status updated to **{new_status}**.")
                    st.rerun()

    # ── Pending Duplicate Review ───────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🔍 Pending Duplicate Review")
    st.markdown(
        "These complaints were flagged as possible duplicates and require admin confirmation."
    )

    pending_df = get_pending_review_complaints()

    if pending_df.empty:
        st.success("✅ No complaints pending review.")
    else:
        for _, prow in pending_df.iterrows():
            pcid = prow.get('complaint_id', 'N/A')
            ptitle = prow.get('title', 'Untitled')
            with st.expander(f"🔎 {pcid} — {ptitle}", expanded=False):
                st.markdown(f"**Complaint ID:** `{pcid}`")
                st.markdown(f"**Title:** {ptitle}")
                st.markdown(f"**Description:** {prow.get('description', 'N/A')}")
                st.markdown(f"**Location:** {prow.get('location', 'N/A')}")
                st.markdown(f"**Department:** {prow.get('department', 'N/A')}")
                sim = prow.get('similarity_score', 0.0)
                if sim and float(sim) > 0:
                    st.markdown(f"**Similarity Score:** {float(sim):.0%}")
                st.markdown(f"**Group ID:** `{prow.get('group_id', 'N/A')}`")

                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    if st.button("✅ Confirm Duplicate", key=f"confirm_dup_{pcid}"):
                        update_duplicate_status(pcid, 'auto_duplicate')
                        grp = prow.get('group_id')
                        if grp:
                            update_group_count(grp)
                        st.success(f"Complaint `{pcid}` confirmed as duplicate.")
                        st.rerun()
                with btn_col2:
                    if st.button("❌ Not a Duplicate", key=f"not_dup_{pcid}"):
                        update_duplicate_status(pcid, 'not_duplicate')
                        st.info(f"Complaint `{pcid}` marked as not a duplicate.")
                        st.rerun()
