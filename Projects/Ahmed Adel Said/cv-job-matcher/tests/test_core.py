import sys
sys.path.insert(0, "src")
import random
from cvmatch.metrics import precision_at_k, ndcg_at_k
from cvmatch.skills import extract_skills
from cvmatch.data_gen import make_cvs, make_jobs


def test_ndcg_perfect_and_worst():
    assert ndcg_at_k([3, 2, 1, 0], 4) == 1.0
    assert ndcg_at_k([0, 1, 2, 3], 4) < 1.0


def test_precision():
    assert precision_at_k([3, 0, 2, 1], 4) == 0.5


def test_extract_skills():
    s = extract_skills("Built REST API in Python with Node.js and CSS")
    assert {"python", "node.js", "css", "rest api"} <= s
    assert "java" not in s and "script" not in s


def test_data_shapes():
    rng = random.Random(0)
    assert len(make_cvs(10, rng)) == 10 and len(make_jobs(8, rng)) == 8
