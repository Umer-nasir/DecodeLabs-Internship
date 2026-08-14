from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TechStackRecommender:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.df: pd.DataFrame = pd.read_csv(data_path)
        self._validate_schema()

        self.vectorizer = TfidfVectorizer(token_pattern=r"[a-zA-Z0-9\+\#\./]+")
        self.item_matrix = self.vectorizer.fit_transform(self.df["skills"])

    def _validate_schema(self) -> None:
        required = {"role", "category", "skills", "description"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"raw_skills.csv is missing required columns: {missing}")

    def ingest(self, user_skills: list[str]) -> str:
        """Capture user state and normalize into a single text blob."""
        cleaned = [s.strip().lower() for s in user_skills if s.strip()]
        return " ".join(cleaned)

    def score(self, user_profile_text: str) -> pd.Series:
        """Vectorize the user profile in the SAME vocabulary space as the
        items, then compute cosine similarity against every item."""
        user_vector = self.vectorizer.transform([user_profile_text])
        scores = cosine_similarity(user_vector, self.item_matrix).flatten()
        return pd.Series(scores, index=self.df.index, name="match_score")

    def recommend(self, user_skills: list[str], top_n: int = 3) -> pd.DataFrame:
        """Run the full IPO pipeline and return the Top-N ranked roles."""
        profile_text = self.ingest(user_skills)

        if not profile_text.strip():
            return self.trending(top_n)

        scores = self.score(profile_text)

        result = self.df.copy()
        result["match_score"] = scores
        result = result.sort_values("match_score", ascending=False)

        if result["match_score"].max() <= 0:
            fallback = self.trending(top_n)
            fallback["match_score"] = 0.0
            fallback["cold_start"] = True
            return fallback

        top = result.head(top_n).copy()
        top["cold_start"] = False
        top["match_pct"] = (top["match_score"] * 100).round(1)
        return top.reset_index(drop=True)

    def trending(self, top_n: int = 3) -> pd.DataFrame:
        """A simple 'global popularity' fallback for brand-new users with
        zero/undetected overlap (User Cold Start bypass strategy)."""
        fallback = self.df.copy()
        fallback["match_score"] = 0.0
        fallback["match_pct"] = 0.0
        fallback["cold_start"] = True
        return fallback.head(top_n).reset_index(drop=True)

    def matched_skills(self, user_skills: list[str], role_skills: str) -> list[str]:
        """Return the intersection between what the user entered and what
        the role requires — used to explain *why* a role was recommended."""
        user_set = {s.strip().lower() for s in user_skills if s.strip()}
        role_set = set(role_skills.lower().split())
        return sorted(user_set & role_set)

    def all_known_skills(self) -> list[str]:
        """Vocabulary of every skill tag across the dataset, for the
        onboarding multiselect widget."""
        vocab = set()
        for row in self.df["skills"]:
            vocab.update(row.split())
        return sorted(vocab)
