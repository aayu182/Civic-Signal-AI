"""
pages/submit_complaint.py
--------------------------
Complaint submission page for CivicSignal AI.

Exposes: show_page()

Flow
----
1. Display form (name, title, description, location, optional category hint).
2. On submit: validate → clean text → classify department → detect duplicates
   → assign/create group → score urgency → save to DB → update vectorizer.
3. Show result with complaint ID, department, urgency, group info.
"""

import sys
import os
import uuid

import streamlit as st

# Ensure project root is importable
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from database import (
    add_complaint, get_all_complaints, update_group_count,
    add_group, get_group_by_id, update_group_urgency
)
from ml.preprocessing import clean_text
from ml.department_classifier import DepartmentClassifier, DEPARTMENTS
from ml.duplicate_detection import DuplicateDetector
from ml.urgency_prediction import predict_urgency

LOCATIONS = [
    'Downtown', 'Residential Area', 'City Center',
    'Suburb', 'Industrial Zone', 'Old Town',
    'Highway Corridor', 'Market District'
]

STATUS_OPTIONS = ['Pending', 'In Progress', 'Resolved']


def _urgency_badge(urgency: str) -> str:
    css_class = {
        'High': 'badge-high',
        'Medium': 'badge-medium',
        'Low': 'badge-low',
    }.get(urgency, 'badge-low')
    return f'<span class="{css_class}">{urgency}</span>'


def show_page():
    st.header("📝 Submit a Complaint")
    st.markdown(
        "Use this form to report a civic issue. Our AI will automatically "
        "detect duplicates, suggest the responsible department, and prioritise urgency."
    )

    # ── Submission form ────────────────────────────────────────────────────────
    with st.form("complaint_form", clear_on_submit=True):
        col1, col2 = st.columns(2)

        with col1:
            citizen_name = st.text_input(
                "Your Name *",
                placeholder="e.g. Ravi Kumar",
                help="Enter your full name"
            )
            title = st.text_input(
                "Complaint Title *",
                placeholder="e.g. Large pothole on Main Road",
                help="A short title describing the issue"
            )
            location = st.selectbox(
                "Area / Location *",
                options=LOCATIONS,
                help="Select the area where the issue is located"
            )

        with col2:
            category_hint = st.selectbox(
                "Category Hint (optional)",
                options=['-- Auto-detect --'] + DEPARTMENTS,
                help="Optionally suggest a department; AI may override based on description"
            )
            description = st.text_area(
                "Problem Description *",
                placeholder=(
                    "Describe the problem in detail (minimum 20 characters). "
                    "Include location details, duration, and impact."
                ),
                height=180,
                help="The more detail you provide, the better the AI can classify the complaint"
            )

        st.markdown("*Fields marked with * are required.*")
        submitted = st.form_submit_button("🚀 Submit Complaint", use_container_width=True)

    if not submitted:
        return

    # ── Validation ─────────────────────────────────────────────────────────────
    errors = []
    if not citizen_name or not citizen_name.strip():
        errors.append("Please enter your name.")
    if not title or not title.strip():
        errors.append("Please enter a complaint title.")
    if not description or not description.strip():
        errors.append("Please enter a problem description.")
    elif len(description.strip()) < 20:
        errors.append("Description must be at least 20 characters long.")

    if errors:
        for err in errors:
            st.error(f"⚠️ {err}")
        return

    # ── Processing ─────────────────────────────────────────────────────────────
    with st.spinner("🤖 Analysing your complaint…"):

        # Generate complaint ID
        complaint_id = "CMP-" + uuid.uuid4().hex[:8].upper()

        # Clean text
        cleaned_desc = clean_text(description)

        # Department classification
        classifier = DepartmentClassifier()

        if category_hint and category_hint != '-- Auto-detect --':
            department = category_hint
            confidence = {}
        else:
            department = classifier.predict(description)
            confidence = classifier.get_confidence(description)

        # Duplicate detection
        detector = DuplicateDetector()
        existing_df = get_all_complaints()
        matches = detector.find_duplicates(description, location, existing_df)

        # Group assignment
        if matches:
            # Use the group from the highest-score match
            best_match = matches[0]
            group_id = best_match['group_id']
            similarity_score = best_match['similarity_score']

            # Increment group report count
            update_group_count(group_id)

            # Fetch updated group for report count
            group_info = get_group_by_id(group_id)
            group_report_count = group_info['total_reports'] if group_info else 1
            is_duplicate = True
        else:
            group_id = "GRP-" + uuid.uuid4().hex[:8].upper()
            similarity_score = 0.0
            group_report_count = 1
            is_duplicate = False

        # Urgency prediction (must run before add_group so the correct urgency is stored)
        urgency, urgency_score = predict_urgency(description, group_report_count)

        if not is_duplicate:
            # Create new group with the correctly computed urgency
            add_group(
                group_id=group_id,
                issue_title=title.strip(),
                location=location,
                department=department,
                urgency=urgency
            )
        else:
            # Update the existing group's urgency if the new complaint raised it
            group_info_for_urgency = get_group_by_id(group_id)
            if group_info_for_urgency:
                urgency_rank = {'High': 2, 'Medium': 1, 'Low': 0}
                current_urgency = group_info_for_urgency.get('urgency', 'Low')
                if urgency_rank.get(urgency, 0) > urgency_rank.get(current_urgency, 0):
                    update_group_urgency(group_id, urgency)

        # Persist complaint
        add_complaint(
            complaint_id=complaint_id,
            citizen_name=citizen_name.strip(),
            title=title.strip(),
            description=description.strip(),
            location=location,
            department=department,
            urgency=urgency,
            status='Pending',
            group_id=group_id,
            similarity_score=similarity_score,
        )

        # Update the duplicate-detection vectorizer with all complaint texts
        all_complaints_df = get_all_complaints()
        if not all_complaints_df.empty:
            detector.update_vectorizer(all_complaints_df['description'].tolist())

    # ── Success display ────────────────────────────────────────────────────────
    st.success("✅ Complaint submitted successfully!")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.markdown("### 📋 Complaint Details")
        st.markdown(f"**Complaint ID:** `{complaint_id}`")
        st.markdown(f"**Name:** {citizen_name.strip()}")
        st.markdown(f"**Title:** {title.strip()}")
        st.markdown(f"**Location:** {location}")

    with result_col2:
        st.markdown("### 🤖 AI Analysis")
        st.markdown(f"**Suggested Department:** {department}")
        st.markdown(
            f"**Urgency Level:** {_urgency_badge(urgency)} *(score: {urgency_score})*",
            unsafe_allow_html=True
        )
        st.markdown(f"**Group ID:** `{group_id}`")

        if confidence:
            top_dept = max(confidence, key=confidence.get)
            top_conf = confidence[top_dept]
            st.markdown(f"**Classifier Confidence:** {top_conf:.0%} → {top_dept}")

    # Duplicate notice
    if is_duplicate:
        st.info(
            f"🔗 **Duplicate Detected!** {group_report_count} citizens have already reported "
            f"a similar issue in **{location}**. Your complaint has been linked to an "
            f"existing issue group ({group_id}) with a similarity score of "
            f"**{similarity_score:.0%}**. This helps the municipality prioritise faster."
        )
    else:
        st.info(
            f"🆕 This appears to be a **new issue**. A new issue group ({group_id}) "
            "has been created. If others report the same problem, it will be linked here."
        )

    st.markdown("---")
    st.markdown(
        "📌 Use the **All Complaints** page to track your complaint status, "
        "or the **Duplicate Groups** page to see how many citizens reported the same issue."
    )
