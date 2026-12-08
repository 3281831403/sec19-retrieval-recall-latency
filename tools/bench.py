"""Benchmark harness for sec19-retrieval-recall-latency.

Run it from the repository root:

    python tools/bench.py --scale small
    python tools/bench.py --scale large

It prints the quality metric and the serialized model size for the selected
workload scale.  Standard library only, no network and no wall clock.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import retrieval as mod

QUALITY_MIN = 0.9
SIZE_MAX = 2700

import math
import random

VOCAB = 130


def make_workload(seed, docs=230, queries=40, terms=7, profile="base"):
    rnd = random.Random(seed)
    vocabulary = ["t%03d" % index for index in range(VOCAB)]
    samples = []
    for _ in range(docs):
        width = terms
        if profile == "wide" and rnd.random() < 0.35:
            width = min(10, terms + 3)
        elif profile == "narrow":
            width = max(4, terms - 2)
        chosen = rnd.sample(vocabulary, width)
        samples.append(chosen)
    asks = []
    truth = []
    for _ in range(queries):
        source = samples[rnd.randrange(len(samples))]
        width = 2 if rnd.random() < 0.7 else 3
        query = rnd.sample(source, min(width, len(source)))
        asks.append(query)
        relevant = []
        for index, doc in enumerate(samples):
            known = set(doc)
            if all(term in known for term in query):
                relevant.append(index)
        truth.append(relevant)
    return {"samples": samples, "queries": asks, "truth": truth}


def quality_of(preds, truth):
    if not truth:
        return 0.0
    total = 0.0
    for pred, want in zip(preds, truth):
        if not want:
            continue
        try:
            ranked = [int(index) for index in pred][:5]
        except (TypeError, ValueError):
            ranked = []
        wanted = set(int(index) for index in want)
        hits = sum(1 for index in ranked if index in wanted)
        total += min(1.0, hits / len(wanted))
    return total / len(truth)


PRED_KIND = "ranking"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_shape(preds, queries):
    assert len(preds) == len(queries), "score must answer every query"
    for pred in preds:
        if PRED_KIND == "count":
            assert isinstance(pred, int) and not isinstance(pred, bool) and pred >= 0
        elif PRED_KIND == "cell":
            if pred is None:
                continue
            assert len(pred) == 3
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
        elif PRED_KIND == "frequency":
            assert _is_number(pred) and 0.0 <= float(pred) <= 1.0
        elif PRED_KIND == "flag":
            assert isinstance(pred, bool)
        elif PRED_KIND == "label":
            assert isinstance(pred, int) and not isinstance(pred, bool) and 0 <= pred < 4
        elif PRED_KIND == "latency":
            assert _is_number(pred) and float(pred) >= 0.0
        elif PRED_KIND == "vector8":
            assert len(pred) == 8
            assert all(_is_number(item) for item in pred)
        elif PRED_KIND == "decision":
            assert pred in (0, 1) and not isinstance(pred, bool)
        elif PRED_KIND == "score":
            assert _is_number(pred)
        elif PRED_KIND == "ranking":
            assert len(pred) <= 5
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
            assert len(set(pred)) == len(pred)
        else:
            raise AssertionError("unknown prediction kind: %r" % (PRED_KIND,))


SCENARIOS = {
    "small": {'docs': 36, 'queries': 30, 'terms': 6},
    "large": {'docs': 230, 'queries': 40, 'terms': 7},
}


def run(scale):
    workload = make_workload(41910, **SCENARIOS[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = list(mod.score(mod.deserialize(data), workload["queries"]))
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    return quality, len(data)


def main():
    parser = argparse.ArgumentParser(description="quality and size benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args()
    quality, size = run(args.scale)
    print("scale=%s quality=%.4f quality_min=%.2f" % (args.scale, quality, QUALITY_MIN))
    print("scale=%s size=%d size_max=%d" % (args.scale, size, SIZE_MAX))
    return 0


if __name__ == "__main__":
    sys.exit(main())
