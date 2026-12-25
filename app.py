"""
app.py
------
CivicSignal AI — Smart Public Complaint Intelligence System
Main Streamlit entry point.

Run with:
    streamlit run app.py

Architecture
------------
- Database and train_model are imported at module level.
- All page imports are LAZY (inside route branches) to avoid Streamlit
  set_page_config conflicts and heavy imports at startup.
- Navigation is stored in st.session_state['page'].
"""

import os
import sys

# Ensure project root is on sys.path before any sibling imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

# ── MUST be first Streamlit call ──────────────────────────────────────────────
st.set_page_config(
    page_title='CivicSignal AI',
    page_icon='🏙️',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ── Load CSS ───────────────────────────────────────────────────────────────────
_CSS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'style.css')
try:
    with open(_CSS_PATH, encoding='utf-8') as _f:
        st.markdown(f'<style>{_f.read()}</style>', unsafe_allow_html=True)
except FileNotFoundError:
    pass

# ── Core startup: DB init + model training ────────────────────────────────────
from database import init_db, get_stats, get_all_complaints, get_all_groups
from ml.train_model import train_if_needed

init_db()
train_if_needed()

# ── Session state defaults ─────────────────────────────────────────────────────
if 'page' not in st.session_state:
    st.session_state['page'] = 'Home Dashboard'

if 'category_grouper' not in st.session_state:
    try:
        from ml.semantic_grouping import IssueCategoryGrouper
        st.session_state['category_grouper'] = IssueCategoryGrouper()
    except Exception as _e:
        st.warning(f"Semantic category grouper unavailable: {_e}")

if 'duplicate_detector' not in st.session_state:
    try:
        from ml.duplicate_detection import DuplicateDetector
        st.session_state['duplicate_detector'] = DuplicateDetector()
    except Exception as _e:
        st.warning(f"Duplicate detector unavailable: {_e}")

# ── Sidebar navigation ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<h1 style='color:#FFFFFF; font-size:1.4rem; margin-bottom:0.25rem;'>"
        "🏙️ CivicSignal AI</h1>"
        "<p style='color:#94A3B8; font-size:0.78rem; margin-top:0;'>"
        "Smart Public Complaint Intelligence</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    _PAGES = [
        '🏠 Home Dashboard',
        '📝 Submit Complaint',
        '📋 All Complaints',
        '🔗 Duplicate Groups',
        '📊 Analytics',
        'ℹ️ About',
    ]

    selected = st.radio(
        "Navigation",
        _PAGES,
        index=_PAGES.index(
            # Map clean name back to emoji name, default to first
            next(
                (p for p in _PAGES if st.session_state['page'] in p),
                _PAGES[0]
            )
        ),
        label_visibility='collapsed',
    )

    # Store clean page name (strip emoji prefix)
    st.session_state['page'] = selected

    st.markdown("---")
    # Quick stats in sidebar
    _stats = get_stats()
    st.markdown(
        f"<div style='color:#CBD5E1; font-size:0.82rem;'>"
        f"📌 Total complaints: <b style='color:#FFFFFF'>{_stats['total_complaints']}</b><br>"
        f"🔗 Issue groups: <b style='color:#FFFFFF'>{_stats['total_groups']}</b><br>"
        f"🔴 High priority: <b style='color:#FC8181'>{_stats['high_priority']}</b>"
        f"</div>",
        unsafe_allow_html=True,
    )


# ── Page routing ───────────────────────────────────────────────────────────────
page = st.session_state['page']

# ══════════════════════════════════════════════════════════════════════════════
# HOME DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if '🏠 Home Dashboard' in page:
    import plotly.express as px
    import plotly.graph_objects as go
    import pandas as pd
    from datetime import datetime, timedelta

    st.markdown(
        "<h1 style='color:#1E3A5F;'>🏙️ CivicSignal AI Dashboard</h1>"
        "<p style='color:#6B7280;'>Smart Public Complaint Intelligence System — "
        "Real-time overview of civic issues.</p>",
        unsafe_allow_html=True,
    )

    stats = get_stats()

    # ── KPI Metric Cards ───────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)

    def _metric_card(col, label: str, value: int, color: str = '#1E3A5F'):
        col.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-value' style='color:{color};'>{value}</div>"
            f"<div class='metric-label'>{label}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    _metric_card(c1, "Total Complaints", stats['total_complaints'])
    _metric_card(c2, "Issue Groups",      stats['total_groups'])
    _metric_card(c3, "Duplicates",        stats['duplicate_complaints'], '#D97706')
    _metric_card(c4, "High Priority",     stats['high_priority'],        '#DC2626')
    _metric_card(c5, "Pending",           stats['pending'],              '#6B7280')
    _metric_card(c6, "Resolved",          stats['resolved'],             '#16A34A')

    # ── Urgency breakdown: CRITICAL / HIGH / MEDIUM / LOW ─────────────────────
    _all_df = get_all_complaints()
    if not _all_df.empty and 'urgency' in _all_df.columns:
        _urg_counts = _all_df['urgency'].str.strip().str.capitalize().value_counts()
        _critical_n = int(_urg_counts.get('Critical', 0))
        _high_n     = int(_urg_counts.get('High',     0))
        _medium_n   = int(_urg_counts.get('Medium',   0))
        _low_n      = int(_urg_counts.get('Low',      0))
    else:
        _critical_n = _high_n = _medium_n = _low_n = 0

    st.markdown(
        "<p style='color:#6B7280; font-size:0.85rem; margin-bottom:0.25rem;'>"
        "⚠️ <b>Urgency Breakdown</b></p>",
        unsafe_allow_html=True,
    )
    _u1, _u2, _u3, _u4 = st.columns(4)
    _metric_card(_u1, "🔴 CRITICAL", _critical_n, '#991B1B')
    _metric_card(_u2, "🟠 HIGH",     _high_n,     '#DC2626')
    _metric_card(_u3, "🟡 MEDIUM",   _medium_n,   '#D97706')
    _metric_card(_u4, "🟢 LOW",      _low_n,      '#16A34A')

    st.markdown("---")

    complaints_df = get_all_complaints()
    groups_df     = get_all_groups()

    PLOTLY_TEMPLATE = "plotly_white"
    URGENCY_COLORS  = {'High': '#DC2626', 'Medium': '#D97706', 'Low': '#16A34A'}
    STATUS_COLORS   = {'Pending': '#6B7280', 'In Progress': '#2563EB', 'Resolved': '#16A34A'}

    if complaints_df.empty:
        st.info(
            "No complaints have been submitted yet. "
            "Head to **Submit Complaint** to add the first one!"
        )
    else:
        # ── Row 1: Dept bar | Urgency pie ──────────────────────────────────────
        row1_col1, row1_col2 = st.columns(2)

        with row1_col1:
            dept_counts = complaints_df['department'].value_counts().reset_index()
            dept_counts.columns = ['department', 'count']
            fig_dept = px.bar(
                dept_counts,
                x='department',
                y='count',
                title='📂 Complaints by Department',
                color='department',
                template=PLOTLY_TEMPLATE,
                labels={'department': 'Department', 'count': 'Complaints'},
            )
            fig_dept.update_layout(
                showlegend=False,
                xaxis_tickangle=-30,
                margin=dict(t=50, b=80),
            )
            st.plotly_chart(fig_dept, use_container_width=True)

        with row1_col2:
            urg_counts = complaints_df['urgency'].value_counts().reset_index()
            urg_counts.columns = ['urgency', 'count']
            fig_urg = px.pie(
                urg_counts,
                names='urgency',
                values='count',
                title='⚠️ Complaints by Urgency',
                color='urgency',
                color_discrete_map=URGENCY_COLORS,
                hole=0.4,
                template=PLOTLY_TEMPLATE,
            )
            fig_urg.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig_urg, use_container_width=True)

        # ── Row 2: Pending vs Resolved per dept | Daily trend ──────────────────
        row2_col1, row2_col2 = st.columns(2)

        with row2_col1:
            pend_res = (
                complaints_df[complaints_df['status'].isin(['Pending', 'Resolved'])]
                .groupby(['department', 'status'])
                .size()
                .reset_index(name='count')
            )
            if not pend_res.empty:
                fig_pr = px.bar(
                    pend_res,
                    x='department',
                    y='count',
                    color='status',
                    barmode='group',
                    color_discrete_map=STATUS_COLORS,
                    title='📊 Pending vs Resolved by Department',
                    labels={'department': 'Department', 'count': 'Count'},
                    template=PLOTLY_TEMPLATE,
                )
                fig_pr.update_layout(xaxis_tickangle=-30, margin=dict(t=50, b=80))
                st.plotly_chart(fig_pr, use_container_width=True)

        with row2_col2:
            complaints_df['created_at_dt'] = pd.to_datetime(
                complaints_df['created_at'], errors='coerce'
            )
            cutoff = datetime.now() - timedelta(days=30)
            recent = complaints_df[complaints_df['created_at_dt'] >= cutoff].copy()

            if not recent.empty:
                daily = (
                    recent.set_index('created_at_dt')
                    .resample('D')['complaint_id']
                    .count()
                    .reset_index()
                )
                daily.columns = ['date', 'count']
                fig_trend = px.line(
                    daily,
                    x='date',
                    y='count',
                    title='📈 Daily Complaint Trend (Last 30 Days)',
                    markers=True,
                    color_discrete_sequence=['#2E86AB'],
                    template=PLOTLY_TEMPLATE,
                    labels={'date': 'Date', 'count': 'Complaints'},
                )
                fig_trend.update_layout(margin=dict(t=50))
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("Not enough data for the daily trend chart.")

        # ── Row 3: Top 5 issue groups ───────────────────────────────────────────
        if not groups_df.empty:
            top5 = groups_df.nlargest(5, 'total_reports')
            fig_top5 = px.bar(
                top5,
                x='total_reports',
                y='issue_title',
                orientation='h',
                title='🏆 Top 5 Most Reported Issues',
                color='urgency',
                color_discrete_map=URGENCY_COLORS,
                labels={'total_reports': 'Reports', 'issue_title': 'Issue'},
                template=PLOTLY_TEMPLATE,
            )
            fig_top5.update_layout(
                yaxis=dict(autorange='reversed'),
                margin=dict(t=50, l=200),
                showlegend=True,
                legend_title='Urgency',
            )
            st.plotly_chart(fig_top5, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# SUBMIT COMPLAINT
# ══════════════════════════════════════════════════════════════════════════════
elif '📝 Submit Complaint' in page:
    from pages.submit_complaint import show_page as _show
    _show()

# ══════════════════════════════════════════════════════════════════════════════
# ALL COMPLAINTS
# ══════════════════════════════════════════════════════════════════════════════
elif '📋 All Complaints' in page:
    from pages.all_complaints import show_page as _show
    _show()

# ══════════════════════════════════════════════════════════════════════════════
# DUPLICATE GROUPS
# ══════════════════════════════════════════════════════════════════════════════
elif '🔗 Duplicate Groups' in page:
    from pages.issue_groups import show_page as _show
    _show()

# ══════════════════════════════════════════════════════════════════════════════
# ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif '📊 Analytics' in page:
    from pages.analytics import show_page as _show
    _show()

# ══════════════════════════════════════════════════════════════════════════════
# ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif 'ℹ️ About' in page:
    st.header("ℹ️ About CivicSignal AI")

    st.markdown("""
    ## 🏙️ CivicSignal AI — Smart Public Complaint Intelligence System

    **CivicSignal AI** is a college minor project that demonstrates how Artificial
    Intelligence and Machine Learning can help municipal corporations manage citizen
    complaints more efficiently.

    ### 🎯 Problem It Solves
    Municipal corporations receive hundreds of complaints daily about the same issues.
    Without intelligent grouping, the same pothole or broken pipe gets logged as hundreds
    of separate tickets — hiding the true urgency of a problem. CivicSignal AI:

    - **Detects near-duplicate complaints** using multilingual Sentence Transformer
      embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) with cosine similarity,
      a location penalty and a human review queue for uncertain matches.
    - **Groups related complaints** so the administration sees a count of affected citizens.
    - **Classifies the responsible department** using Multinomial Naive Bayes.
    - **Scores urgency** using a transparent rule-based system.
    - **Semantic Issue Grouping** (`ml/semantic_grouping.py`) clusters complaints by
      meaning using sentence embeddings and cosine similarity, so related complaints
      written in English, Hindi or Hinglish are automatically grouped together even
      when their wording differs.
    - **Rule-based Urgency Classification** (`ml/urgency_prediction.py`) assigns one of
      four levels — CRITICAL, HIGH, MEDIUM or LOW — using configurable keyword rules
      and context signals (safety risk, affected population, sensitive locations).
    """)

    st.markdown("---")

    st.markdown("### ⚙️ Technology Stack")
    tech_data = {
        'Component':   ['Frontend',   'Backend',  'ML / NLP',       'Classifier',          'Duplicate Detection',  'Semantic Grouping',    'Urgency Classification', 'Database', 'Visualisation'],
        'Technology':  ['Streamlit',  'Python 3', 'NLTK + Sentence Transformers',  'Multinomial Naive Bayes', 'Sentence Transformers + Cosine Similarity', 'IssueCategoryGrouper', 'Rule-based (4 levels)', 'SQLite',   'Plotly'],
    }
    import pandas as pd
    st.dataframe(pd.DataFrame(tech_data), hide_index=True, use_container_width=True)

    st.markdown("---")

    st.markdown("""
    ### 📐 ML Pipeline Explained

    1. **Text cleaning** (`ml/preprocessing.py`) — lowercase, remove digits/punctuation,
       tokenise, remove stopwords.
    2. **TF-IDF vectorisation** — converts each complaint description into a numerical
       vector based on word importance across the corpus.
    3. **Semantic duplicate detection** — each description is embedded with a
       multilingual Sentence Transformer; cosine similarity between embeddings,
       with a location penalty (x0.6) when complaints come from different areas.
       Adjusted similarity >= 0.88 auto-groups as a duplicate; 0.68-0.88 is
       queued for admin review; below 0.68 is treated as a new issue.
    4. **Naive Bayes classification** — trained on 71 labelled sample complaints;
       predicts the responsible department from the cleaned description.
    5. **Rule-based urgency scoring** — keyword matching assigns CRITICAL, HIGH, MEDIUM or
       LOW based on safety signals, emergency context, affected population and
       sensitive-location indicators. Score ≥ CRITICAL threshold → CRITICAL, and so on.
    6. **Semantic issue grouping** (`ml/semantic_grouping.py`) — clusters complaints by
       meaning using `IssueCategoryGrouper`; supports English, Hindi and Hinglish via
       configurable cosine-similarity thresholds.

    ### ⚠️ Limitations
    - Trained on a small sample dataset (60 rows); real-world accuracy requires a larger
      labelled corpus.
    - Duplicate detection is text-based; two complaints about the same physical location
      written very differently may not be linked.
    - Urgency is rule-based, not a trained model — complex edge cases may be mis-scored.
    - No user authentication; this is a demonstration system, not a production deployment.

    ### 📌 How to Run
    ```bash
    pip install -r requirements.txt
    streamlit run app.py
    ```
    """)

    st.markdown("---")
    st.markdown(
        "<p style='color:#6B7280; font-size:0.82rem;'>"
        "CivicSignal AI · College Minor Project · MIT License"
        "</p>",
        unsafe_allow_html=True,
    )
