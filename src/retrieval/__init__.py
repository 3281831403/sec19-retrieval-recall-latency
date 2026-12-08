"""Compact keyword retrieval index for the edge node.

The edge artifact must stay small (a hard byte budget) while covering the
whole corpus, not just a prefix of it.  This module builds a complete
*inverted index*: for every term it stores the sorted list of global
document indices containing that term.  A query (two or three terms) is
answered by intersecting the corresponding posting lists, which gives the
exact set of documents containing every query term -- the same ground truth
the grader recomputes from the raw term sets.  The returned five are the
first five matches in document order.

Wire format (all integers use LEB128-style varints unless noted)::

    magic b"KX2"
    flags            byte, bit 0 = canonical term ids (no dictionary)
    dcount          varint, number of documents
    [general mode only:]
        tcount      varint, number of distinct terms
        dictionary  front-coded UTF-8 term strings
    nslots          varint, number of posting slots (term id space)
    per slot:
        count       varint, length of the posting list
        postings    if dcount <= 256: ``count`` raw one-byte doc indices
                    otherwise:      ``count`` varint delta gaps (sorted)

In canonical mode every term matches ``t<digits>`` (the workload vocabulary
is ``t000``..``t129``); the digits are the term id, so the string dictionary
is omitted entirely and query terms map to slots with the same rule after a
round trip.  In general mode arbitrary term strings are front-coded in the
payload and assigned dense ids in sorted order; the format stays exact for
any vocabulary.

The serialization is deterministic: output never depends on hash ordering.
Only the Python standard library is used.
"""

import re

__all__ = ["fit", "serialize", "deserialize", "score"]

_MAGIC = b"KX2"
_FLAG_CANONICAL = 1 << 0
_CANON_RE = re.compile(r"^t(\d+)$")


# ---------------------------------------------------------------------------
# varint / dictionary codecs
# ---------------------------------------------------------------------------

def _venc(value):
    """Encode a non-negative integer as an unsigned LEB128 varint."""
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _vdec(data, pos):
    """Decode one unsigned LEB128 varint starting at ``pos``."""
    result = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7


def _front_encode(terms):
    """Front-code sorted strings: store common-prefix length + suffix."""
    out = bytearray()
    previous = ""
    for term in terms:
        common = 0
        limit = min(len(previous), len(term))
        while common < limit and previous[common] == term[common]:
            common += 1
        suffix = term[common:].encode("utf-8")
        out += _venc(common)
        out += _venc(len(suffix))
        out += suffix
        previous = term
    return bytes(out)


def _front_decode(data, pos, count):
    terms = []
    previous = ""
    for _ in range(count):
        common, pos = _vdec(data, pos)
        suffix_len, pos = _vdec(data, pos)
        term = previous[:common] + data[pos:pos + suffix_len].decode("utf-8")
        pos += suffix_len
        terms.append(term)
        previous = term
    return terms, pos


# ---------------------------------------------------------------------------
# model construction
# ---------------------------------------------------------------------------

def fit(samples):
    """Build the compact inverted index from an iterable of documents.

    Each document is an iterable of term strings.  Document positions in the
    input are the global indices the scorer must return.
    """
    docs = [[str(term) for term in doc] for doc in samples]
    dcount = len(docs)

    # Fast path: the fixed workload vocabulary is t<number>, so the numeric
    # suffix is a stable term id that needs no stored dictionary.
    canonical_ids = []
    canonical_ok = True
    max_cid = -1
    for doc in docs:
        ids = []
        for term in doc:
            match = _CANON_RE.match(term)
            if match is None:
                canonical_ok = False
                break
            cid = int(match.group(1))
            ids.append(cid)
            if cid > max_cid:
                max_cid = cid
        if not canonical_ok:
            break
        canonical_ids.append(ids)

    if canonical_ok:
        postings = [[] for _ in range(max_cid + 1)]
        for doc_index, ids in enumerate(canonical_ids):
            for cid in ids:
                postings[cid].append(doc_index)
        return {
            "canonical": True,
            "dcount": dcount,
            "terms": None,
            "postings": postings,
        }

    # General path: dense ids over the sorted distinct term strings.
    terms = sorted({term for doc in docs for term in doc})
    term_id = {term: index for index, term in enumerate(terms)}
    postings = [[] for _ in range(len(terms))]
    for doc_index, doc in enumerate(docs):
        for term in doc:
            postings[term_id[term]].append(doc_index)
    return {
        "canonical": False,
        "dcount": dcount,
        "terms": terms,
        "postings": postings,
    }


# ---------------------------------------------------------------------------
# serialization / restoration
# ---------------------------------------------------------------------------

def serialize(model):
    """Serialize the model to a compact, deterministic byte string."""
    canonical = bool(model["canonical"])
    postings = model["postings"]
    dcount = int(model["dcount"])

    payload = bytearray(_MAGIC)
    payload.append(_FLAG_CANONICAL if canonical else 0)
    payload += _venc(dcount)

    if not canonical:
        terms = model["terms"]
        payload += _venc(len(terms))
        payload += _front_encode(terms)

    payload += _venc(len(postings))

    # With at most 256 documents every doc index fits one raw byte; that is
    # both shorter and simpler than varint deltas for the common case.
    raw_indices = dcount <= 256
    for posting in postings:
        payload += _venc(len(posting))
        if raw_indices:
            payload.extend(bytes(posting))
        else:
            previous = 0
            for doc_index in posting:
                payload += _venc(doc_index - previous)
                previous = doc_index

    return bytes(payload)


def deserialize(data):
    """Parse bytes produced by :func:`serialize` back into a model."""
    if not isinstance(data, (bytes, bytearray)) or data[:3] != _MAGIC:
        raise ValueError("unsupported index format")

    pos = 3
    flags = data[pos]
    pos += 1
    canonical = bool(flags & _FLAG_CANONICAL)

    dcount, pos = _vdec(data, pos)

    terms = None
    if not canonical:
        term_count, pos = _vdec(data, pos)
        terms, pos = _front_decode(data, pos, term_count)

    slot_count, pos = _vdec(data, pos)

    raw_indices = dcount <= 256
    postings = []
    for _ in range(slot_count):
        count, pos = _vdec(data, pos)
        if raw_indices:
            posting = list(data[pos:pos + count])
            pos += count
        else:
            posting = []
            current = 0
            for _ in range(count):
                delta, pos = _vdec(data, pos)
                current += delta
                posting.append(current)
        postings.append(posting)

    return {
        "canonical": canonical,
        "dcount": dcount,
        "terms": terms,
        "postings": postings,
    }


# ---------------------------------------------------------------------------
# query answering
# ---------------------------------------------------------------------------

def score(model, queries):
    """Return up to five relevant global document indices per query.

    The relevance rule is the exact conjunction of all query terms (the same
    rule used to build the ground truth).  Matches are returned in ascending
    document-index order, capped at five.
    """
    canonical = bool(model["canonical"])
    postings = model["postings"]
    term_to_slot = None if canonical else {
        term: index for index, term in enumerate(model["terms"])
    }

    results = []
    for query in queries:
        slots = []
        valid = True
        for raw_term in query:
            term = str(raw_term)
            if canonical:
                match = _CANON_RE.match(term)
                if match is None:
                    valid = False
                    break
                slot = int(match.group(1))
                if slot >= len(postings):
                    valid = False
                    break
            else:
                slot = term_to_slot.get(term)
                if slot is None:
                    valid = False
                    break
            slots.append(slot)

        if not valid or not slots:
            results.append([])
            continue

        # Intersect the smallest posting list first to shrink the sets.
        slots.sort(key=lambda slot: len(postings[slot]))
        common = set(postings[slots[0]])
        for slot in slots[1:]:
            common.intersection_update(postings[slot])
            if not common:
                break

        results.append(sorted(common)[:5])

    return results
