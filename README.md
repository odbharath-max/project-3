# Tech Stack Recommender

## DecodeLabs - Artificial Intelligence Project 3

### Project Title
AI Recommendation Logic

### Objective

The objective of this project is to build a simple recommendation
system that recommends career paths based on a user's technical
skills and preferences.

The system uses content-based recommendation logic to compare
the user's skills with the skills associated with different job
roles.

---

## Technologies Used

- Python
- Flask
- HTML
- CSS
- Scikit-learn
- CSV Dataset

---

## Recommendation Method

The recommendation pipeline consists of:

1. User Input
2. TF-IDF Vectorization
3. Cosine Similarity
4. Similarity Score Calculation
5. Ranking
6. Top 3 Recommendations

### Process

User Skills
       ↓
TF-IDF Vectorization
       ↓
Cosine Similarity
       ↓
Similarity Scores
       ↓
Ranking
       ↓
Top 3 Career Recommendations

---

## Example Input

Python, Cloud, Automation

## Example Output

1. DevOps Engineer
2. System Administrator
3. Cloud Engineer

The exact ranking and scores depend on the dataset and
the skills entered by the user.

---

## Project Structure

project 3/
│
├── main.py
├── app.py
├── raw_skills.csv
├── requirements.txt
├── README.md
│
└── templates/
    └── index.html

---

## How to Run

### Step 1: Install required packages

```bash
pip install -r requirements.txt