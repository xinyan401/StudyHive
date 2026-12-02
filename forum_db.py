"""
SQLite storage for the StudyHive forum.

The forum is seeded with real student-related questions filtered
from QQP, so duplicate detection works on realistic content from
the first run.
"""

import json
import random
import re
import sqlite3
from datetime import datetime, timedelta

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    body TEXT DEFAULT '',
    author TEXT DEFAULT 'student',
    category TEXT DEFAULT 'General',
    votes INTEGER DEFAULT 0,
    views INTEGER DEFAULT 0,
    source TEXT DEFAULT 'user',
    created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id INTEGER NOT NULL,
    body TEXT NOT NULL,
    author TEXT DEFAULT 'student',
    votes INTEGER DEFAULT 0,
    created TEXT NOT NULL,
    FOREIGN KEY (question_id) REFERENCES questions(id)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,          -- 'duplicate_prevented', 'posted_anyway', 'posted'
    question_id INTEGER,
    matched_id INTEGER,
    probability REAL,
    created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS demo_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    forum_question_id INTEGER NOT NULL,
    paraphrase TEXT NOT NULL
);
"""

CATEGORIES = {
    "Programming": ["python", "java", "javascript", "c\\+\\+", "coding", "programming",
                    "programmer", "code", "html", "css", "sql", "android", "web development",
                    "software", "developer", "github", "algorithm", "algorithms"],
    "Data Science & AI": ["machine learning", "data science", "data scientist", "deep learning",
                          "artificial intelligence", "neural network", "\\bai\\b", "big data",
                          "statistics", "data analyst", "analytics"],
    "Exams & Study": ["exam", "exams", "study", "studying", "gre", "gmat", "ielts", "toefl",
                      "jee", "neet", "upsc", "gate", "cat exam", "sat", "preparation",
                      "prepare", "revision", "notes", "concentrate", "focus"],
    "University Life": ["university", "universities", "college", "colleges", "campus",
                        "semester", "professor", "lecture", "degree", "gpa", "cgpa", "phd",
                        "masters", "mba", "undergraduate", "graduate", "student", "students",
                        "scholarship", "admission", "iit", "nit"],
    "Careers & Internships": ["internship", "internships", "career", "job", "jobs",
                              "interview", "resume", "\\bcv\\b", "salary", "placement",
                              "hiring", "recruiter", "fresher", "freshers"],
    "Math & Science": ["math", "maths", "mathematics", "calculus", "algebra", "physics",
                       "chemistry", "biology", "engineering", "electrical", "mechanical"],
}
CATEGORY_RE = {c: re.compile(r"\b(" + "|".join(k) + r")\b", re.I) for c, k in CATEGORIES.items()}
BLOCK_RE = re.compile(r"\b(sex|porn|hate|kill|suicide|trump|hillary|modi|muslim|hindu|"
                      r"christian|religion|god|gay|girlfriend|boyfriend|dating|nude|drug|weed)\b", re.I)


def categorise(title):
    hits = [(c, len(r.findall(title))) for c, r in CATEGORY_RE.items()]
    hits = [h for h in hits if h[1] > 0]
    if not hits:
        return None
    return max(hits, key=lambda h: h[1])[0]


def connect():
    con = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def is_student_question(q):
    return (15 <= len(q) <= 160 and q.endswith("?") and not BLOCK_RE.search(q)
            and categorise(q) is not None)


def seed(train_df, validation_df, n_questions, rng_seed=42):
    """Create a fresh forum database from QQP questions."""
    rng = random.Random(rng_seed)
    con = connect()
    con.executescript("DROP TABLE IF EXISTS questions; DROP TABLE IF EXISTS answers;"
                      "DROP TABLE IF EXISTS events; DROP TABLE IF EXISTS demo_pairs;")
    con.executescript(SCHEMA)

    # 1. Demo pairs: duplicates from the validation split (never used for training).
    #    One side goes into the forum, the other becomes a "try this" paraphrase.
    dups = validation_df[validation_df["label"] == 1]
    demo = []
    for q1, q2 in zip(dups["question1"], dups["question2"]):
        if is_student_question(q1) and is_student_question(q2) and q1.lower() != q2.lower():
            demo.append((q1, q2))
    rng.shuffle(demo)
    demo = demo[:24]

    # 2. Forum content: unique student-related questions from the training split.
    seen = set(q1.lower() for q1, _ in demo) | set(q2.lower() for _, q2 in demo)
    pool = []
    for q in list(train_df["question1"]) + list(train_df["question2"]):
        key = q.lower()
        if key not in seen and is_student_question(q):
            seen.add(key)
            pool.append(q)
    rng.shuffle(pool)
    pool = pool[:n_questions]

    start = datetime.now() - timedelta(days=120)
    rows = [(q, "") for q in pool] + [(q1, "") for q1, _ in demo]
    rng.shuffle(rows)
    authors = ["aisyah", "wei_jie", "arjun", "nurul", "daniel", "mei_ling", "hafiz",
               "priya", "jason", "farah", "kumar", "siti", "alex", "zara"]
    for i, (title, body) in enumerate(rows):
        created = start + timedelta(minutes=int(i * 120 * 24 * 60 / max(len(rows), 1)))
        con.execute(
            "INSERT INTO questions (title, body, author, category, votes, views, source, created) "
            "VALUES (?, ?, ?, ?, 0, 0, 'qqp', ?)",
            (title, body, rng.choice(authors), categorise(title) or "General",
             created.strftime("%Y-%m-%d %H:%M:%S")))
    for q1, q2 in demo:
        qid = con.execute("SELECT id FROM questions WHERE title = ?", (q1,)).fetchone()[0]
        con.execute("INSERT INTO demo_pairs (forum_question_id, paraphrase) VALUES (?, ?)", (qid, q2))
    con.commit()
    total = con.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
    con.close()
    return total, len(demo)


def ensure_schema():
    con = connect()
    con.executescript(SCHEMA)
    con.commit()
    con.close()


def log_event(kind, question_id=None, matched_id=None, probability=None):
    con = connect()
    con.execute("INSERT INTO events (kind, question_id, matched_id, probability, created) "
                "VALUES (?, ?, ?, ?, ?)", (kind, question_id, matched_id, probability, now()))
    con.commit()
    con.close()


def to_json(row):
    return json.dumps(dict(row))
