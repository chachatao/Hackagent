"""
Feature 1: Synthetic Data Generation
Upload real patient data → extract statistical profiles → generate privacy-safe synthetic data.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import RAW_DIR, SYNTHETIC_DIR
from core.data_loader import load_and_sample_patients, load_all_tables, save_tables, load_raw_tables
from core.profiler import profile_all
from core.synthesizer import synthesize_all, save_synthetic, load_synthetic
from core.validator import validate_all, report_summary


st.set_page_config(page_title="Synthetic Generation", page_icon="🧬", layout="wide")
st.title("Synthetic Data Generation")
st.markdown(
    "Upload real patient data, analyze statistical features, and generate "
    "privacy-safe synthetic data that preserves population-level patterns."
)

# --- Section 1: Data Source ---
st.header("1. Data Source")

col1, col2 = st.columns(2)

with col1:
    use_demo = st.button("Use Demo Data (10K patients)", type="primary", use_container_width=True)

with col2:
    uploaded_file = st.file_uploader("Or upload patients CSV", type="csv")

# Load data
if use_demo or "raw_tables" not in st.session_state:
    if use_demo:
        with st.spinner("Loading and sampling 10,000 patients from Synthea dataset..."):
            # Check if already cached
            if RAW_DIR.exists() and any(RAW_DIR.glob("*.parquet")):
                tables = load_raw_tables()
                st.session_state.raw_tables = tables
            else:
                patients = load_and_sample_patients()
                tables = load_all_tables(patients)
                save_tables(tables)
                st.session_state.raw_tables = tables
        st.success(f"Loaded {len(st.session_state.raw_tables['patients'])} patients with "
                   f"{len(st.session_state.raw_tables.get('conditions', []))} condition records")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state.raw_tables = {"patients": df}
    st.success(f"Uploaded {len(df)} rows")

# Show preview
if "raw_tables" in st.session_state:
    with st.expander("Preview: Patients Data (first 10 rows)"):
        st.dataframe(st.session_state.raw_tables["patients"].head(10), use_container_width=True)

    # --- Section 2: Statistical Profile ---
    st.header("2. Statistical Profile")

    if "profile" not in st.session_state:
        with st.spinner("Computing statistical profile..."):
            st.session_state.profile = profile_all(st.session_state.raw_tables)

    profile = st.session_state.profile

    # Charts grid
    chart_col1, chart_col2, chart_col3 = st.columns(3)

    with chart_col1:
        # Age histogram
        if "patients" in profile and "age_histogram" in profile["patients"]:
            age_data = profile["patients"]["age_histogram"]
            fig = px.bar(
                x=list(age_data.keys()), y=list(age_data.values()),
                labels={"x": "Age Group", "y": "Count"},
                title="Age Distribution",
                color_discrete_sequence=["#2E86C1"],
            )
            st.plotly_chart(fig, use_container_width=True)

    with chart_col2:
        # Gender distribution
        if "patients" in profile and "gender" in profile["patients"]:
            gender_data = profile["patients"]["gender"]
            fig = px.pie(
                names=list(gender_data.keys()), values=list(gender_data.values()),
                title="Gender Distribution",
                color_discrete_sequence=["#2E86C1", "#E74C3C"],
            )
            st.plotly_chart(fig, use_container_width=True)

    with chart_col3:
        # Race distribution
        if "patients" in profile and "race" in profile["patients"]:
            race_data = profile["patients"]["race"]
            fig = px.bar(
                x=list(race_data.values()), y=list(race_data.keys()),
                orientation="h",
                labels={"x": "Proportion", "y": "Race"},
                title="Race Distribution",
                color_discrete_sequence=["#2E86C1"],
            )
            st.plotly_chart(fig, use_container_width=True)

    chart_col4, chart_col5, chart_col6 = st.columns(3)

    with chart_col4:
        # Top conditions
        if "conditions" in profile and "top_conditions" in profile["conditions"]:
            cond = profile["conditions"]["top_conditions"]
            top10 = dict(list(cond.items())[:10])
            fig = px.bar(
                x=list(top10.values()), y=list(top10.keys()),
                orientation="h",
                labels={"x": "Count", "y": "Condition"},
                title="Top 10 Conditions",
                color_discrete_sequence=["#E67E22"],
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

    with chart_col5:
        # Top medications
        if "medications" in profile and "top_medications" in profile["medications"]:
            meds = profile["medications"]["top_medications"]
            top10 = dict(list(meds.items())[:10])
            # Shorten long medication names
            short_names = {k[:40] + "..." if len(k) > 40 else k: v for k, v in top10.items()}
            fig = px.bar(
                x=list(short_names.values()), y=list(short_names.keys()),
                orientation="h",
                labels={"x": "Count", "y": "Medication"},
                title="Top 10 Medications",
                color_discrete_sequence=["#27AE60"],
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

    with chart_col6:
        # Top cities
        if "patients" in profile and "top_cities" in profile["patients"]:
            cities = profile["patients"]["top_cities"]
            top10 = dict(list(cities.items())[:10])
            fig = px.bar(
                x=list(top10.values()), y=list(top10.keys()),
                orientation="h",
                labels={"x": "Patient Count", "y": "City"},
                title="Top 10 Cities",
                color_discrete_sequence=["#8E44AD"],
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

    # --- Section 3: Generate Synthetic Data ---
    st.header("3. Generate Synthetic Data")

    if st.button("Generate Synthetic Data", type="primary", use_container_width=True):
        with st.spinner("Training GaussianCopula models and generating synthetic data..."):
            progress = st.progress(0, text="Starting synthesis...")

            start_time = time.time()
            synthetic_tables = synthesize_all(st.session_state.raw_tables)
            elapsed = time.time() - start_time

            progress.progress(80, text="Saving synthetic data...")
            save_synthetic(synthetic_tables)

            progress.progress(90, text="Validating distributions...")
            report = validate_all(st.session_state.raw_tables, synthetic_tables)
            summary = report_summary(report)

            progress.progress(100, text="Done!")

            st.session_state.synthetic_tables = synthetic_tables
            st.session_state.quality_report = summary
            st.session_state.synthesis_time = elapsed

        st.success(f"Synthetic data generated in {elapsed:.1f}s!")

    # --- Section 4: Comparison Dashboard ---
    if "synthetic_tables" in st.session_state:
        st.header("4. Comparison: Real vs Synthetic")

        synth_profile = profile_all(st.session_state.synthetic_tables)

        # Side-by-side age distribution
        comp_col1, comp_col2 = st.columns(2)

        with comp_col1:
            st.subheader("Real Data")
            if "age_histogram" in profile.get("patients", {}):
                age_real = profile["patients"]["age_histogram"]
                fig = px.bar(
                    x=list(age_real.keys()), y=list(age_real.values()),
                    title="Age Distribution (Real)",
                    color_discrete_sequence=["#2E86C1"],
                )
                st.plotly_chart(fig, use_container_width=True)

        with comp_col2:
            st.subheader("Synthetic Data")
            if "age_histogram" in synth_profile.get("patients", {}):
                age_synth = synth_profile["patients"]["age_histogram"]
                fig = px.bar(
                    x=list(age_synth.keys()), y=list(age_synth.values()),
                    title="Age Distribution (Synthetic)",
                    color_discrete_sequence=["#E74C3C"],
                )
                st.plotly_chart(fig, use_container_width=True)

        # Quality Report
        st.subheader("Distribution Quality Scores")
        if "quality_report" in st.session_state:
            report_df = st.session_state.quality_report

            def color_status(val):
                colors = {"good": "background-color: #27AE60; color: white",
                          "fair": "background-color: #F39C12; color: white",
                          "poor": "background-color: #E74C3C; color: white"}
                return colors.get(val, "")

            st.dataframe(
                report_df.style.applymap(color_status, subset=["status"]),
                use_container_width=True,
            )

        # Download buttons
        st.subheader("Download Synthetic Data")
        dl_col1, dl_col2, dl_col3 = st.columns(3)
        for i, (name, df) in enumerate(st.session_state.synthetic_tables.items()):
            col = [dl_col1, dl_col2, dl_col3][i % 3]
            with col:
                csv = df.to_csv(index=False)
                st.download_button(
                    f"Download {name}.csv",
                    csv,
                    f"synthetic_{name}.csv",
                    "text/csv",
                    use_container_width=True,
                )
