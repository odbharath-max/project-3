import csv
from sklearn.feature_extraction.text import TfidfVectorizer

# --------------------------------
# 1. Read the dataset
# --------------------------------

job_roles = []
job_skills = []

with open("raw_skills.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        job_roles.append(row["job_role"])
        job_skills.append(row["skills"])


# --------------------------------
# 2. Get user input
# --------------------------------

print("================================")
print("     TECH STACK RECOMMENDER")
print("================================")

print("\nEnter at least 3 skills separated by commas.")

user_input = input("Your skills: ")

user_skills = [
    skill.strip().lower()
    for skill in user_input.split(",")
    if skill.strip()
]

# Normalize common skill names
skill_aliases = {
    "cloud computing": "cloud",
    "amazon web services": "aws",
    "microsoft azure": "azure",
    "javascript": "javascript",
    "machine learning": "machine learning",
    "database": "databases"
}

user_skills = [
    skill_aliases.get(skill, skill)
    for skill in user_skills
]

if len(user_skills) < 3:
    print("\nPlease enter at least 3 skills.")
    exit()

# Combine the three skills into one profile
user_profile = " ".join(user_skills)
# --------------------------------
# Check user skills
# --------------------------------

available_skills = set()

for skills in job_skills:
    for skill in skills.split(","):
        available_skills.add(skill.strip().lower())

unknown_skills = [
    skill for skill in user_skills
    if skill not in available_skills
]

if unknown_skills:
    print("\nWarning: These skills are not in our dataset:")
    print(", ".join(unknown_skills))
    print("They may not affect the recommendation score.")


# --------------------------------
# 3. Create TF-IDF vectors
# --------------------------------

all_text = job_skills + [user_profile]

vectorizer = TfidfVectorizer()

vectors = vectorizer.fit_transform(all_text)

job_vectors = vectors[:-1]
user_vector = vectors[-1]


# --------------------------------
# 4. Display the vector information
# --------------------------------

print("\nYour selected skills:")
print(user_skills)

print("\nTF-IDF processing completed!")

print("Number of job roles:", len(job_roles))
print("Number of features:", len(vectorizer.get_feature_names_out()))
# --------------------------------
# 5. Calculate Cosine Similarity
# --------------------------------

from sklearn.metrics.pairwise import cosine_similarity

similarity_scores = cosine_similarity(user_vector, job_vectors)

# Display similarity scores
print("\nSimilarity Scores:")

for i, score in enumerate(similarity_scores[0]):
    print(f"{job_roles[i]}: {score:.2f}")
    # --------------------------------
# 6. Sort and get Top 3
# --------------------------------

results = []

for i, score in enumerate(similarity_scores[0]):
    results.append((job_roles[i], score))

# Sort from highest similarity to lowest
results.sort(key=lambda x: x[1], reverse=True)

# Get Top 3 recommendations
top_3 = results[:3]

print("\n================================")
print("   TOP 3 RECOMMENDATIONS")
print("================================")

for rank, (job, score) in enumerate(top_3, start=1):

    job_index = job_roles.index(job)
    skills = job_skills[job_index]

    print(f"\n{rank}. {job}")
    print(f"   Match Score: {score:.2f}")
    print(f"   Relevant Skills: {skills}") 