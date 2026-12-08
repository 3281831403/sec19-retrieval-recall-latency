"""Public acceptance tests for sec19-retrieval-recall-latency.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it, scores through the restored copy and then asserts the two
objectives together: the quality floor and the serialized size ceiling.
"""

import json
import math
import random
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


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, workload["queries"]))
    check_shape(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)
    return quality, size


def test_index_baseline():
    assert_balanced(1991, docs=230, queries=40, terms=7)


def test_wide_documents():
    assert_balanced(1992, docs=240, queries=40, terms=7, profile='wide')


def test_narrow_documents():
    assert_balanced(1993, docs=220, queries=40, terms=8, profile='narrow')


def test_roundtrip_index():
    workload = make_workload(1994, docs=200, queries=40, terms=7)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = list(mod.score(mod.deserialize(data_first), workload["queries"]))
    again = list(mod.score(mod.deserialize(data_second), workload["queries"]))
    assert preds == again, "restored models must score identically"
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert len(data_first) <= SIZE_MAX, "size %d above %d" % (len(data_first), SIZE_MAX)
    assert len(preds) == len(workload["queries"])


def test_more_queries():
    assert_balanced(1995, docs=210, queries=120, terms=7)

