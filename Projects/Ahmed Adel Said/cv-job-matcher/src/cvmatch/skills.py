"""Skill vocabulary and a simple skill extractor."""
import re

ROLES = {
    "Backend Developer": {
        "core": ["python", "django", "flask", "sql", "postgresql", "rest api", "docker", "git"],
        "extra": ["redis", "aws", "celery", "microservices", "linux", "ci/cd"],
    },
    "Frontend Developer": {
        "core": ["javascript", "react", "html", "css", "typescript", "git", "rest api"],
        "extra": ["next.js", "tailwind", "redux", "jest", "figma", "webpack"],
    },
    "Full Stack Developer": {
        "core": ["javascript", "react", "node.js", "express", "mongodb", "rest api", "git"],
        "extra": ["typescript", "docker", "sql", "aws", "next.js", "ci/cd"],
    },
    "Data Scientist": {
        "core": ["python", "pandas", "numpy", "scikit-learn", "statistics", "sql", "machine learning"],
        "extra": ["tensorflow", "pytorch", "nlp", "data visualization", "feature engineering", "spark"],
    },
    "ML Engineer": {
        "core": ["python", "machine learning", "pytorch", "docker", "scikit-learn", "git"],
        "extra": ["tensorflow", "mlflow", "aws", "kubernetes", "deep learning", "ci/cd"],
    },
    "DevOps Engineer": {
        "core": ["linux", "docker", "kubernetes", "ci/cd", "aws", "terraform", "git"],
        "extra": ["ansible", "prometheus", "python", "bash", "grafana", "jenkins"],
    },
    "Mobile Developer": {
        "core": ["flutter", "dart", "rest api", "git", "firebase"],
        "extra": ["kotlin", "swift", "react native", "sqlite", "ci/cd", "figma"],
    },
    "QA Engineer": {
        "core": ["manual testing", "selenium", "test cases", "jira", "sql"],
        "extra": ["python", "postman", "cypress", "ci/cd", "api testing", "git"],
    },
}

ALL_SKILLS = sorted({s for r in ROLES.values() for s in r["core"] + r["extra"]})
_PATTERNS = {s: re.compile(r"(?<![a-z0-9+#])" + re.escape(s) + r"(?![a-z0-9+#])") for s in ALL_SKILLS}


def extract_skills(text: str) -> set:
    """Return the known skills that appear in a text."""
    t = text.lower()
    return {s for s, p in _PATTERNS.items() if p.search(t)}
