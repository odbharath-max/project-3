from flask import Flask, request, render_template
import csv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


app = Flask(__name__)


# --------------------------------
# Load job-role dataset
# --------------------------------

job_roles = []
job_skills = []

with open("raw_skills.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        job_roles.append(row["job_role"])
        job_skills.append(row["skills"])


# --------------------------------
# Recommendation function
# --------------------------------

def get_recommendations(user_skills):

    # Combine user's skills into one profile
    user_profile = " ".join(user_skills)

    # Combine job skills and user profile
    all_text = job_skills + [user_profile]

    # --------------------------------
    # TF-IDF Vectorization
    # --------------------------------

    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform(all_text)

    job_vectors = vectors[:-1]
    user_vector = vectors[-1]

    # --------------------------------
    # Cosine Similarity
    # --------------------------------

    similarity_scores = cosine_similarity(
        user_vector,
        job_vectors
    )

    results = []

    # --------------------------------
    # Calculate results
    # --------------------------------

    for i, score in enumerate(similarity_scores[0]):

        # Convert job skills into a list
        role_skills = [
            skill.strip().lower()
            for skill in job_skills[i].split(",")
        ]

        # Find matching skills
        matched_skills = [
            skill
            for skill in user_skills
            if skill in role_skills
        ]

        # Convert score
        score_value = round(float(score), 2)
        score_percentage = round(score_value * 100)

        # Determine match level
        if score_percentage >= 70:
            match_level = "Excellent"
        elif score_percentage >= 40:
            match_level = "Good"
        elif score_percentage >= 20:
            match_level = "Fair"
        else:
            match_level = "Low"

        results.append({
            "job": job_roles[i],
            "score": score_value,
            "percentage": score_percentage,
            "match_level": match_level,
            "skills": job_skills[i],
            "matched_skills": matched_skills
        })

    # --------------------------------
    # Sort by highest score
    # --------------------------------

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    # --------------------------------
    # Return Top 3
    # --------------------------------

    return results[:3]


# --------------------------------
# Home page
# --------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    recommendations = []
    error = None
    user_skills = []

    if request.method == "POST":

        skills_input = request.form.get(
            "skills",
            ""
        )

        # --------------------------------
        # Convert input into skill list
        # --------------------------------

        user_skills = [
            skill.strip().lower()
            for skill in skills_input.split(",")
            if skill.strip()
        ]

        # --------------------------------
        # Normalize common skill names
        # --------------------------------

        skill_aliases = {
            "cloud computing": "cloud",
            "amazon web services": "aws",
            "microsoft azure": "azure",
            "database": "databases"
        }

        user_skills = [
            skill_aliases.get(
                skill,
                skill
            )
            for skill in user_skills
        ]

        # --------------------------------
        # Validate minimum skills
        # --------------------------------

        if len(user_skills) < 3:

            error = "Please enter at least 3 skills."

        else:

            recommendations = get_recommendations(
                user_skills
            )

    return render_template(
        "index.html",
        recommendations=recommendations,
        error=error,
        user_skills=user_skills
    )


# --------------------------------
# Start Flask server
# --------------------------------

if __name__ == "__main__":

    app.run(
        debug=True
    )