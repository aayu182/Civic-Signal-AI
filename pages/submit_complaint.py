"""
pages/submit_complaint.py
--------------------------
Complaint submission page for CivicSignal AI.

Exposes: show_page()

Flow
----
1. Display form (name, title, description, location, optional category hint).
2. On submit: validate → clean text → classify department → classify category
   → detect duplicates → assign/create group → score urgency → save to DB
   → update vectorizer.
3. Show result with complaint ID, department, category, urgency, group info.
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
    add_group, get_group_by_id, update_group_urgency,
    save_embedding, get_all_embeddings, update_duplicate_status,
    update_complaint_category, update_urgency_details,
)
from ml.preprocessing import clean_text
from ml.department_classifier import DepartmentClassifier, DEPARTMENTS
from ml.duplicate_detection import DuplicateDetector, explain_duplicate
from ml.urgency_prediction import predict_urgency
from ml.semantic_grouping import IssueCategoryGrouper

LOCATIONS = [
    'Downtown', 'Residential Area', 'City Center',
    'Suburb', 'Industrial Zone', 'Old Town',
    'Highway Corridor', 'Market District'
]

STATUS_OPTIONS = ['Pending', 'In Progress', 'Resolved']


def _urgency_badge(urgency: str) -> str:
    css_class = {
        # 'badge-critical' does not exist in style.css, so Critical reuses the
        # red high-urgency badge style (visual identity preserved).
        'CRITICAL': 'badge-high',
        'HIGH': 'badge-high',
        'MEDIUM': 'badge-medium',
        'LOW': 'badge-low',
    }.get(urgency.upper(), 'badge-low')
    return f'<span class="{css_class}">{urgency}</span>'


def show_page():
    st.header("📝 Submit a Complaint")
    st.markdown(
        "Use this form to report a civic issue. Our AI will automatically "
        "detect duplicates, suggest the responsible department, and prioritise urgency."
    )

    # ── Load existing embeddings into detector cache once per session ──────────
    if 'embeddings_loaded' not in st.session_state:
        detector_init = DuplicateDetector()
        db_embeddings = get_all_embeddings()
        detector_init.load_embeddings_from_db(db_embeddings)
        st.session_state['_detector'] = detector_init
        st.session_state['embeddings_loaded'] = True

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

    # ── Rerun guard ────────────────────────────────────────────────────────────
    # Generate complaint ID before the guard so we can use it as the key.
    complaint_id = "CMP-" + uuid.uuid4().hex[:8].upper()

    # Rerun guard: a freshly generated UUID can never equal the previously
    # stored one, so we fingerprint the submitted content instead. Identical
    # resubmissions (e.g. a Streamlit rerun replaying the same form values)
    # are skipped instead of inserting twice.
    import hashlib
    _fp = hashlib.md5(
        f"{citizen_name.strip()}|{title.strip()}|{description.strip()}".encode('utf-8')
    ).hexdigest()
    if st.session_state.get('last_submission_fp') == _fp:
        st.info("This exact complaint was just submitted — it has not been saved again.")
        return

    # ── Processing ─────────────────────────────────────────────────────────────
    with st.spinner("🤖 Analysing your complaint…"):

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

        # Category classification (issue type grouping)
        if 'category_grouper' not in st.session_state:
            st.session_state['category_grouper'] = IssueCategoryGrouper()
        grouper = st.session_state['category_grouper']
        category, category_confidence = grouper.classify_category(cleaned_desc)

        # Duplicate detection
        detector = st.session_state.get('_detector', DuplicateDetector())
        existing_df = get_all_complaints()
        matches = detector.find_duplicates(description, location, existing_df, new_department=department)

        # Group assignment
        if matches:
            # Use the group from the highest-score match
            best_match = matches[0]
            group_id = best_match['group_id']
            similarity_score = best_match['penalised_similarity']
            dup_status = best_match['duplicate_status']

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
            dup_status = 'not_duplicate'
            best_match = None

        # Urgency prediction — returns (urgency, confidence_score, explanation)
        urgency, urgency_score, urgency_explanation = predict_urgency(description, group_report_count)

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
                urgency_rank = {'CRITICAL': 3, 'HIGH': 2, 'MEDIUM': 1, 'LOW': 0}
                current_urgency = group_info_for_urgency.get('urgency', 'LOW')
                if urgency_rank.get(urgency.upper(), 0) > urgency_rank.get(current_urgency.upper(), 0):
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

        # Store category
        update_complaint_category(complaint_id, category)

        # Store urgency details (score + explanation)
        update_urgency_details(complaint_id, urgency, urgency_score, urgency_explanation)

        # Save embedding to DB and warm the in-session cache.
        # NOTE: we embed the RAW description (not the cleaned text) so that
        # stored embeddings match what find_duplicates compares against —
        # it encodes raw descriptions for uncached rows.
        embedding = detector.encode(description.strip())
        if embedding is not None:
            save_embedding(complaint_id, embedding)
            detector.add_to_cache(complaint_id, embedding)

        # Store duplicate status
        update_duplicate_status(complaint_id, dup_status)

    # ── Mark submission so reruns do not reprocess ─────────────────────────────
    st.session_state['last_submission_fp'] = _fp

    # ── Success display ────────────────────────────────────────────────────────
    st.success("✅ Complaint submitted successfully!")

    with st.expander("📋 Complaint Details", expanded=True):
        detail_col1, detail_col2 = st.columns(2)

        with detail_col1:
            st.markdown("### 📋 Submission Info")
            st.markdown(f"**Complaint ID:** `{complaint_id}`")
            st.markdown(f"**Name:** {citizen_name.strip()}")
            st.markdown(f"**Title:** {title.strip()}")
            st.markdown(f"**Location:** {location}")
            st.markdown(f"**Group ID:** `{group_id}`")
            # Duplicate status
            if is_duplicate:
                st.info(f"🔗 Grouped with existing issue — {group_report_count} report(s)")
            else:
                st.info("🆕 New issue group created")

        with detail_col2:
            st.markdown("### 🤖 AI Analysis")
            st.markdown(f"**Suggested Department:** {department}")
            st.markdown(f"**Issue Category:** {category} *(confidence: {category_confidence:.0%})*")

            # Urgency with confidence badge
            urgency_display = urgency.upper()
            st.markdown(
                f"**Urgency Level:** {_urgency_badge(urgency_display)} "
                f"*(confidence: {urgency_score:.0%})*",
                unsafe_allow_html=True
            )
            st.metric(label="Urgency Confidence", value=f"{urgency_score:.0%}", delta=urgency_display)

            if confidence:
                top_dept = max(confidence, key=confidence.get)
                top_conf = confidence[top_dept]
                st.markdown(f"**Classifier Confidence:** {top_conf:.0%} → {top_dept}")

    # Urgency explanation expander
    with st.expander("🔍 Urgency Explanation", expanded=False):
        st.caption(urgency_explanation)

    # Duplicate notice
    if is_duplicate and best_match is not None:
        if best_match['duplicate_status'] == 'auto_duplicate':
            st.info(
                f"🔗 **Similar complaint already reported** by {group_report_count} citizens. "
                f"Your complaint has been auto-grouped with an existing issue ({group_id}). "
                f"Similarity: **{similarity_score:.0%}**."
            )
        else:
            st.warning(
                f"⚠️ **Possibly similar** to an existing complaint. "
                f"Flagged for admin review. Group: {group_id}. "
                f"Similarity: **{similarity_score:.0%}**."
            )
        st.markdown("**🔍 Similarity Explanation:**")
        st.caption(explain_duplicate(best_match))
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
