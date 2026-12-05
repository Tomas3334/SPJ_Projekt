"""Webové odporúčanie hesiel GND pre anglické a nemecké knihy."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
from threading import Lock

from flask import Flask, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data import Record, load_gnd, load_split
from encoders import DenseEncoder, MAX_CHARS, TfidfEncoder
from fusion import fuse
from retrieval import knn_predict, most_frequent_subjects, top_n_neighbors

ROOT = Path(__file__).resolve().parent
COLLECTION = "tib-core-subjects"
MODEL = "intfloat/multilingual-e5-base"
INDEX_KEY = f"{COLLECTION}_train+dev_idx"
N_RECOMMENDATIONS = 5
TITLE_LIMIT = 500
ABSTRACT_LIMIT = MAX_CHARS - TITLE_LIMIT - 2
GND_CODE = re.compile(r"(?:gnd:|https?://d-nb\.info/gnd/)([0-9][0-9X-]*)\Z")
EXAMPLES = {
    "en": {
        "title": "Machine learning for renewable energy systems",
        "abstract": "This book introduces machine learning for predicting wind and solar power generation. "
                    "It covers time series forecasting, the analysis of weather data, and applications "
                    "in electricity grids and energy storage.",
    },
    "de": {
        "title": "Grundlagen der Robotik in der Produktion",
        "abstract": "Dieses Fachbuch behandelt Industrieroboter und die Automatisierung von Fertigungsprozessen. "
                    "Es erläutert die Kinematik von Manipulatoren, die Steuerung von Robotersystemen "
                    "sowie den Einsatz von Sensoren in der industriellen Fertigung.",
    },
}


class BookRecommender:
    """Rovnaké vyhľadávanie a fúzia ako v teste, s jedným novým záznamom."""

    def __init__(self, data_root: Path, cache_dir: Path, device: str | None, *, prepare=False):
        folder = data_root / "TIBKAT" / COLLECTION / "data"
        records = load_split(folder / "train") + load_split(folder / "dev")
        texts = [record.text for record in records]
        self.subjects = [record.subjects for record in records]
        self.fallback = most_frequent_subjects(self.subjects)
        self.dense = DenseEncoder(MODEL, device=device, cache_dir=cache_dir)
        self.dense_index = self.dense.encode(texts, cache_key=INDEX_KEY, cache_only=not prepare)
        self.lexical = TfidfEncoder().fit(texts)
        self.lexical_index = self.lexical.encode(texts).tocsc()
        vocab = data_root / "GND/dataset/GND-Subjects-tib-core.json"
        self.labels = {entry["Code"]: entry["Name"] for entry in load_gnd(vocab)}
        self.lock = Lock()

    def recommend(self, title: str, abstract: str) -> list[dict]:
        text = Record("", "Book", "", title, abstract).text
        results = []
        # Jeden proces zdieľa enkóder aj index medzi požiadavkami.
        with self.lock:
            for encoder, index, neighbors, power in (
                (self.dense, self.dense_index, 200, 64),
                (self.lexical, self.lexical_index, 300, 3),
            ):
                indices, similarities = top_n_neighbors(encoder.encode([text]), index, n=neighbors)
                ranked = knn_predict(indices, similarities, self.subjects, neighbors, power, fallback=self.fallback)
                results.append(ranked[0])
        return [
            {
                "code": code,
                "name": self.labels.get(code) or code,
                "url": f"https://d-nb.info/gnd/{identifier[1]}" if (identifier := GND_CODE.fullmatch(code)) else None,
            }
            for code in fuse(*results, dense_weight=0.50)[:N_RECOMMENDATIONS]
        ]


def create_app(recommender=None):
    web = Flask(__name__)
    web.config["MAX_CONTENT_LENGTH"] = 48_000
    init_lock = Lock()

    def get_recommender():
        nonlocal recommender
        with init_lock:
            if recommender is None:
                recommender = load_recommender()
            return recommender

    def page(*, title="", abstract="", results=None, error=None, status=200):
        return render_template(
            "books.html", title=title, abstract=abstract, results=results, error=error,
            examples=EXAMPLES, title_limit=TITLE_LIMIT, abstract_limit=ABSTRACT_LIMIT,
        ), status

    @web.get("/")
    def home():
        example = EXAMPLES.get(request.args.get("example", ""), {})
        return page(**example)

    @web.post("/")
    def suggest():
        title = request.form.get("title", "").strip()
        abstract = request.form.get("abstract", "").strip()
        if not title or not abstract or len(title) > TITLE_LIMIT or len(abstract) > ABSTRACT_LIMIT:
            return page(title=title[:TITLE_LIMIT], abstract=abstract[:ABSTRACT_LIMIT],
                        error="Enter a title and abstract within the character limits.", status=400)
        try:
            results = get_recommender().recommend(title, abstract)
        except Exception:
            web.logger.exception("Book recommendation unavailable")
            return page(title=title, abstract=abstract, status=503,
                        error="Recommendations are temporarily unavailable. Please try again later.")
        return page(title=title, abstract=abstract, results=results)

    @web.errorhandler(413)
    def request_too_large(_error):
        return page(error="The request exceeded the character limits. Shorten the abstract and try again.", status=413)

    return web


def load_recommender(*, prepare=False):
    data = os.environ.get("SPJ_DATA_ROOT", ROOT / "data/llms4subjects/shared-task-datasets")
    cache = os.environ.get("SPJ_CACHE_DIR", ROOT / "runs/cache")
    return BookRecommender(Path(data), Path(cache), os.getenv("SPJ_DEVICE"), prepare=prepare)


app = create_app()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Pripraví e5 embeddingy a overí index.")
    args = parser.parse_args()
    if args.prepare:
        recommender = load_recommender(prepare=True)
        for language, example in EXAMPLES.items():
            results = recommender.recommend(**example)
            print(f"{language}: {', '.join(heading['name'] for heading in results)}")
    else:
        app.run(host="127.0.0.1", port=8080)
