"""
pages/all_complaints.py
------------------------
All Complaints management page for CivicSignal AI.

Exposes: show_page()

Features
--------
- Full-text search across complaint_id, title, description, citizen_name.
- Filter by department, urgency, status.
- Expandable rows showing full complaint details + inline status update.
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
)
from ml.department_classifier import DEPARTMENTS

URGENCY_OPTIONS = ['All', 'High', 'Medium', 'Low']
STATUS_OPTIONS  = ['All', 'Pending', 'In Progress', 'Resolved']

_DEPT_OPTIONS = ['All'] + DEPARTMENTS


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
    st.header("📋 All Complaints")

    # ── Search & filter bar ────────────────────────────────────────────────────
    st.markdown("### 🔍 Search & Filter")
    search_col, dept_col, urg_col, stat_col = st.columns([3, 2, 1.5, 1.5])

    with search_col:
        query = st.text_input(
            "Search",
            placeholder="Search by ID, title, description or name…",
            label_visibility="collapsed"
        )
    with dept_col:
        dept_filter = st.selectbox("Department", _DEPT_OPTIONS, label_visibility="collapsed")
    with urg_col:
        urg_filter = st.selectbox("Urgency", URGENCY_OPTIONS, label_visibility="collapsed")
    with stat_col:
        stat_filter = st.selectbox("Status", STATUS_OPTIONS, label_visibility="collapsed")

    # Fetch filtered complaints
    df = search_complaints(
        query=query,
        department=dept_filter if dept_filter != 'All' else '',
        urgency=urg_filter if urg_filter != 'All' else '',
        status=stat_filter if stat_filter != 'All' else '',
    )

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
