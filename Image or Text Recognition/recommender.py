
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load the job roles + required skills dataset."""
    df = pd.read_csv(csv_path)
    return df


def build_similarity_scores(user_skills: list[str], df: pd.DataFrame):
    """
    Core of the recommender.
    Converts the user's skills AND every job's required skills into
    TF-IDF vectors that live in the SAME vocabulary space, then
    measures cosine similarity between the user and every job.
    """

    # --- STEP 1: INGESTION ---
    # Turn the user's skill list into a single space-separated string,
    # e.g. ["Python", "Cloud", "Automation"] -> "Python Cloud Automation"
    user_profile_text = " ".join(user_skills)

    # Build the full corpus: user profile + every job's skill description.
    # They MUST be vectorized together so they share the same vocabulary
    # (this is the "shared vocabulary space" from the slides).
    corpus = [user_profile_text] + df["required_skills"].tolist()

    # --- STEP 2: SCORING ---
    # TfidfVectorizer automatically does the TF-IDF math for us:
    # - counts term frequency (TF) per document
    # - down-weights common words, up-weights rare/specific ones (IDF)
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    # Row 0 = the user's vector. The rest = each job role's vector.
    user_vector = tfidf_matrix[0:1]
    job_vectors = tfidf_matrix[1:]

    # Cosine similarity = angle-based closeness between user and each job.
    # Output is an array of scores between 0 (no match) and 1 (perfect match).
    scores = cosine_similarity(user_vector, job_vectors)[0]

    df = df.copy()
    df["match_score"] = scores
    return df


def get_top_recommendations(user_skills: list[str], df: pd.DataFrame, top_n: int = 3):
    """Runs the full pipeline and returns the Top-N job matches."""

    scored_df = build_similarity_scores(user_skills, df)

    # --- STEP 3: SORTING ---
    sorted_df = scored_df.sort_values(by="match_score", ascending=False)

    # --- STEP 4: FILTERING ---
    top_matches = sorted_df.head(top_n)

    return top_matches[["job_role", "match_score"]]


def main():
    print("=" * 50)
    print("   TECH STACK RECOMMENDER - DecodeLabs")
    print("=" * 50)

    df = load_dataset("raw_skills.csv")

    # --- Cold Start guard: require at least 3 skills ---
    raw_input_str = input(
        "\nEnter at least 3 skills, separated by commas "
        "(e.g. Python, Cloud, Automation): "
    )
    user_skills = [skill.strip() for skill in raw_input_str.split(",") if skill.strip()]

    if len(user_skills) < 3:
        print("\n⚠️  Please enter at least 3 skills for accurate matching.")
        return

    results = get_top_recommendations(user_skills, df, top_n=3)

    print(f"\nBased on your skills ({', '.join(user_skills)}), "
          f"your top career matches are:\n")

    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        percent = round(row["match_score"] * 100, 1)
        print(f"{rank}. {row['job_role']}  —  {percent}% match")


if __name__ == "__main__":
    main()
