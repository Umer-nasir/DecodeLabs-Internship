# Tech Stack Recommender

Content-based recommendation engine (TF-IDF + Cosine Similarity) that maps a
user's skills to their best-fit tech career roles. Built for DecodeLabs
Project 3: AI Recommendation Logic.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`.

## Project structure

```
tech-stack-recommender/
├── app.py            # Streamlit UI (3 tabs: recommender, pipeline explainer, dataset/admin)
├── engine.py          # UI-agnostic recommendation engine (IPO pipeline)
├── data/
│   └── raw_skills.csv # Item catalog: job roles + skill tags
└── requirements.txt
```

`engine.py` has zero Streamlit imports on purpose — it's a plain Python
class (`TechStackRecommender`) so you can reuse it behind a FastAPI endpoint,
a CLI, or unit tests without touching the UI layer.

## How it works

1. **Ingestion** — user selects skills via the UI (multiselect + free text).
2. **Scoring** — skills + job-role skill tags are vectorized into the same
   TF-IDF space, then compared with cosine similarity.
3. **Sorting** — roles are ranked by descending similarity score.
4. **Filtering** — only the Top-N roles are shown.
5. **Cold Start fallback** — if a profile shares zero vocabulary with the
   dataset, the app shows a "Trending" fallback instead of a meaningless
   all-zero ranking.

## Turning this into a real product — next steps

This is a solid, working MVP. Here's the roadmap I'd suggest for making it
a shippable product, roughly in priority order:

1. **Deploy it** — Streamlit Community Cloud (free, fastest) or Render.
   Push this folder to a GitHub repo, connect it, done in ~5 minutes.
2. **Grow the dataset** — 20 roles is a good demo size. For real use, expand
   `raw_skills.csv` to 100+ roles, or scrape/curate from real job postings
   (LinkedIn, Indeed listings) so skill tags reflect actual market demand.
3. **Persist user profiles** — right now skills reset every session. Add a
   lightweight backend (SQLite/Postgres via Supabase, or Firebase) to save
   a user's profile and recommendation history across visits.
4. **Real click-through data → true collaborative signal later** — once you
   have users, log which recommended roles they click into. That data lets
   you eventually blend in collaborative filtering on top of the current
   content-based engine (hybrid recommender), which is a strong portfolio
   upgrade.
5. **Auth + saved profiles** — if you persist data, add basic auth
   (Streamlit doesn't have this natively — `streamlit-authenticator` package
   is the common route) so users can log back in.
6. **API layer** — wrap `engine.py` in a small FastAPI service so the same
   logic can power a mobile app or a browser extension later, not just this
   Streamlit UI.
7. **Better skill matching** — right now matching is exact-token overlap
   after TF-IDF. Consider synonym handling (e.g. "js" == "javascript") via
   a small alias dictionary, since the training kit specifically flags this
   as a failure mode ("Web Design" vs. "Frontend Development").
8. **Analytics** — track most-requested skills and most-recommended roles
   to understand what your users actually want (useful both as product
   insight and as a talking point in interviews/portfolio).

If you want, I can help with any of these next — deployment is usually the
fastest win to make this feel like a "real" product you can share a link to.
