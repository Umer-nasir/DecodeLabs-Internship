import pandas as pd
import streamlit as st

from engine import TechStackRecommender

DATA_PATH = "data/raw_skills.csv"

st.set_page_config(
    page_title="Tech Stack Recommender | DecodeLabs",
    page_icon="🧭",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f7f8f4 !important;
        color: #1f2421 !important;
    }
    .stApp, .stApp p, .stApp span, .stApp label, .stApp li,
    h1, h2, h3, h4, h5, h6, .stMarkdown, .stCaption {
        color: #1f2421 !important;
    }
    [data-testid="stCaptionContainer"] { color: #5b6259 !important; }
    [data-testid="stHeader"] { background-color: rgba(0,0,0,0) !important; }
    [data-testid="stSidebar"] { background-color: #eef0e8 !important; }

    .match-card {
        background: #ffffff;
        border: 1px solid #e3e6dd;
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 14px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        color: #1f2421 !important;
    }
    .match-card p, .match-card b, .match-card span { color: #1f2421 !important; }
    .match-rank {
        display:inline-block; background:#4a5d3a; color:white !important;
        border-radius: 50%; width:28px; height:28px; text-align:center;
        line-height:28px; font-weight:600; margin-right:10px;
    }
    .pill {
        display:inline-block; background:#eef1e8; color:#4a5d3a !important;
        border-radius:999px; padding:2px 10px; font-size:12px;
        margin:2px 4px 0 0; border:1px solid #d7ddca;
    }
    .pill-matched {
        background:#e5f0e0; color:#3b6b2e !important; border:1px solid #bcdcae; font-weight:600;
    }
    .cold-start-banner {
        background:#fff6e5; border:1px solid #f0d996; border-radius:10px;
        padding:10px 16px; color:#7a5b12 !important; margin-bottom:16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine():
    return TechStackRecommender(DATA_PATH)


engine = load_engine()

if "history" not in st.session_state:
    st.session_state.history = []


st.title("🧭 Tech Stack Recommender")
st.caption(
    "AI Recommendation Logic · Project 3 Capstone — DecodeLabs Industrial Training Kit"
)
st.write(
    "Tell the engine your skills and career interests. It vectorizes your profile "
    "with **TF-IDF**, compares it against every job role using **Cosine Similarity**, "
    "and returns your **Top-3** best-fit career paths — pure content-based filtering, "
    "no historical user data required."
)

tab_recommend, tab_pipeline, tab_dataset = st.tabs(
    ["🎯 Get Recommendations", "⚙️ How the Engine Works", "📄 Dataset"]
)


with tab_recommend:
    left, right = st.columns([1, 1.4], gap="large")

    with left:
        st.subheader("Step 1 · Ingestion")
        st.caption("Select at least 3 skills so the engine has enough signal to match confidently.")

        known_skills = engine.all_known_skills()
        selected = st.multiselect(
            "Pick your skills / tools",
            options=known_skills,
            default=["python", "sql", "cloud"],
            help="These come from the same vocabulary space as the job-role dataset.",
        )

        custom_input = st.text_input(
            "Add any other skills (comma-separated)",
            placeholder="e.g. tensorflow, react, automation",
        )
        custom_skills = [s.strip().lower() for s in custom_input.split(",") if s.strip()]

        top_n = st.slider("How many roles to recommend?", min_value=1, max_value=8, value=3)

        run = st.button("🔍 Find my best-fit roles", type="primary", use_container_width=True)

        all_skills = list(dict.fromkeys(selected + custom_skills)) 

        if all_skills:
            st.markdown("**Your profile so far:**")
            st.markdown(
                " ".join(f"<span class='pill'>{s}</span>" for s in all_skills),
                unsafe_allow_html=True,
            )

        if len(all_skills) < 3 and not run:
            st.info("Add at least 3 skills for the most accurate match — you can still run it earlier for a preview.")

    with right:
        st.subheader("Step 2–4 · Scoring → Sorting → Filtering")

        if run:
            if not all_skills:
                st.warning("Please select or type at least one skill first.")
            else:
                results = engine.recommend(all_skills, top_n=top_n)
                st.session_state.history.append(
                    {"skills": ", ".join(all_skills), "top_role": results.iloc[0]["role"]}
                )

                if results["cold_start"].iloc[0]:
                    st.markdown(
                        "<div class='cold-start-banner'>⚠️ <b>Cold Start detected</b> — none of your "
                        "entered skills overlap with our vocabulary yet, so we're showing "
                        "<b>trending roles</b> instead of a personalized match. Try adding more "
                        "common tech skills (e.g. python, sql, aws) for a real score.</div>",
                        unsafe_allow_html=True,
                    )

                st.markdown(f"**Top {len(results)} recommended roles:**")

                for i, row in results.iterrows():
                    matched = engine.matched_skills(all_skills, row["skills"])
                    pct = row["match_pct"] if not row["cold_start"] else None

                    score_html = (
                        f"<span style='float:right; font-weight:700; color:#4a5d3a;'>{pct}% match</span>"
                        if pct is not None
                        else "<span style='float:right; font-weight:600; color:#a67c1e;'>Trending</span>"
                    )

                    matched_pills = "".join(
                        f"<span class='pill pill-matched'>{s}</span>" for s in matched
                    ) or "<span class='pill'>no direct overlap</span>"

                    st.markdown(
                        f"""
                        <div class="match-card">
                            <span class="match-rank">{i+1}</span>
                            <b style="font-size:18px;">{row['role']}</b>
                            <span class="pill">{row['category']}</span>
                            {score_html}
                            <p style="color:#555; margin:8px 0 6px 0;">{row['description']}</p>
                            <div><b style="font-size:12px; color:#888;">MATCHED SKILLS:</b><br>{matched_pills}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                if not results["cold_start"].iloc[0]:
                    st.bar_chart(
                        results.set_index("role")["match_pct"],
                        color="#4a5d3a",
                    )

                csv = results[["role", "category", "match_pct", "description"]].to_csv(index=False)
                st.download_button(
                    "⬇️ Download results as CSV",
                    data=csv,
                    file_name="tech_stack_recommendations.csv",
                    mime="text/csv",
                )
        else:
            st.info("Your ranked recommendations will appear here once you click **Find my best-fit roles**.")

    if st.session_state.history:
        with st.expander(f"🕓 Session history ({len(st.session_state.history)})"):
            st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)


with tab_pipeline:
    st.subheader("The Input → Process → Output architecture")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 📥 Input")
        st.write("Your selected skills are captured and normalized into a user-state profile.")
    with c2:
        st.markdown("#### ⚙️ Process")
        st.write(
            "Skills are mapped into a shared **TF-IDF vector space**. "
            "**Cosine similarity** measures the angle between your profile "
            "vector and each job role's vector — ignoring magnitude, so a "
            "short profile isn't penalized against a role with many tags."
        )
    with c3:
        st.markdown("#### 📤 Output")
        st.write("Scores are sorted descending and truncated to a Top-N list to avoid choice overload.")

    st.divider()
    st.subheader("Why Cosine Similarity, not Euclidean Distance?")
    st.write(
        "Euclidean distance is sensitive to vector *magnitude* — a role with a much longer "
        "skills list would look artificially 'far away' even if every one of your skills matches. "
        "Cosine similarity instead measures *orientation* — how closely two vectors point in the "
        "same direction — giving a clean 0–1 score that behaves like an intuitive percentage match."
    )

    st.subheader("Why TF-IDF instead of raw binary overlap?")
    st.write(
        "A simple 1/0 overlap count treats generic tags (like \"python\" or \"sql\", which appear in "
        "almost every role) the same as rare, highly descriptive ones (like \"solidity\" or \"terraform\"). "
        "TF-IDF down-weights common terms and up-weights specific ones, so rare skill matches move the "
        "needle more than generic ones."
    )

    st.subheader("Handling the Cold Start problem")
    st.write(
        "If a user's skill profile shares no vocabulary with the dataset, cosine similarity returns "
        "0 for every role — the math has nothing to work with. This app bypasses that with a "
        "**trending fallback**: instead of showing a misleading Top-N of all-zero scores, it surfaces "
        "a default set of roles until the user provides skills the engine recognizes."
    )


with tab_dataset:
    st.subheader("Item catalog: `raw_skills.csv`")
    st.caption("Each row is one 'item' in the recommendation engine — a job role and its associated skill tags.")
    st.dataframe(engine.df, use_container_width=True, hide_index=True)

    with st.expander("➕ Add a new job role (extends the live catalog for this session)"):
        with st.form("add_role_form"):
            new_role = st.text_input("Role name")
            new_category = st.text_input("Category")
            new_skills = st.text_input("Skills (space-separated, lowercase)")
            new_desc = st.text_area("Description")
            submitted = st.form_submit_button("Add role")

            if submitted:
                if not (new_role and new_skills):
                    st.error("Role name and skills are required.")
                else:
                    new_row = pd.DataFrame(
                        [{"role": new_role, "category": new_category or "Other",
                          "skills": new_skills.lower(), "description": new_desc}]
                    )
                    engine.df = pd.concat([engine.df, new_row], ignore_index=True)
                    engine.item_matrix = engine.vectorizer.fit_transform(engine.df["skills"])
                    st.success(f"Added '{new_role}' to this session's catalog. Recommendations will now include it.")
                    st.rerun()

st.divider()
st.caption("Built on the DecodeLabs Project 3 (AI Recommendation Logic) capstone — TF-IDF + Cosine Similarity content-based filtering.")