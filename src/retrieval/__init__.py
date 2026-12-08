"""Retrieval index (initial implementation).

The edge index keeps a bounded document budget so the artifact fits the node and
stays constant as the corpus grows.
"""

_BUDGET = 40
_MAGIC = b"RT0"
_SEP = bytes([0])


def fit(samples):
    docs = []
    for doc in list(samples)[:_BUDGET]:
        docs.append([str(term) for term in doc])
    return {"docs": docs}


def score(model, queries):
    docs = model["docs"]
    out = []
    for query in queries:
        terms = [str(term) for term in query]
        ranked = []
        for index, doc in enumerate(docs):
            known = set(doc)
            hits = 0
            for term in terms:
                if term in known:
                    hits += 1
            ranked.append((-hits, index))
        ranked.sort()
        out.append([index for _neg, index in ranked[:5]])
    return out


def serialize(model):
    payload = bytearray(_MAGIC)
    for doc in model["docs"]:
        blob = _SEP.join(str(term).encode("utf-8") for term in doc)
        payload.append(len(blob) & 0xFF)
        payload.extend(blob)
    return bytes(payload)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported index format")
    body = data[3:]
    docs = []
    position = 0
    while position < len(body):
        length = body[position]
        position += 1
        blob = body[position:position + length]
        position += length
        docs.append([term.decode("utf-8") for term in blob.split(_SEP) if term])
    return {"docs": docs}
