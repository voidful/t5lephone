"""Phone-level T5 span corruption and round-trip validation."""
import csv
import re

from .main import encode_phone

_SENTINEL = re.compile(r"<extra_id_(\d+)>")
_MAX_SPANS = 99  # leave ID 99 for the final sentinel


def encode_line(line):
    """Use one unit per whitespace-delimited IPA phone, preserving repeats."""
    clean = line.replace("ˈ", "").replace("ˌ", "")
    if not clean.strip() or "<" in clean or ">" in clean:
        raise ValueError("Expected space-separated IPA without special tokens.")
    return [encode_phone(phone) for phone in clean.split()]


def make_pair(units, rng, probability=0.15, poisson_lam=3):
    """Spend an exact rounded phone budget, reserving a gap between spans."""
    if not 0 < probability < 1:
        raise ValueError("mask probability must be between 0 and 1 (exclusive)")
    if not 0 < poisson_lam <= 1000000:
        raise ValueError("poisson_lam must be positive and at most 1000000")
    size = len(units)
    if not size or not all(units):
        raise ValueError("A training example needs at least one non-empty unit.")
    budget = max(1, min(size - 1, int(size * probability + 0.5)))
    available = size - budget
    lengths = []
    remaining = budget
    while remaining and len(lengths) < min(_MAX_SPANS, available + 1):
        length = min(remaining, max(1, int(rng.poisson(poisson_lam))))
        lengths.append(length)
        remaining -= length
    lengths[-1] += remaining
    # A cut is the number of unmasked phones before the corresponding span.
    cuts = sorted(rng.choice(available + 1, size=len(lengths), replace=False).tolist())
    source, target = [], []
    cursor = consumed = 0
    for index, (cut, length) in enumerate(zip(cuts, lengths)):
        start = cut + consumed
        tag = f"<extra_id_{index}>"
        source.extend(units[cursor:start])
        source.append(tag)
        target.append(tag)
        target.extend(units[start:start + length])
        cursor = start + length
        consumed += length
    source.extend(units[cursor:])
    target.append(f"<extra_id_{len(lengths)}>")
    return "".join(source), "".join(target)


def reconstruct(source, target):
    """Check consecutive, matched sentinel IDs and reinsert the missing content."""
    markers = _SENTINEL.findall(source)
    if not 1 <= len(markers) <= _MAX_SPANS or markers != [str(i) for i in range(len(markers))]:
        raise ValueError("Source needs consecutive <extra_id_0>, <extra_id_1>, ... markers.")
    pieces = _SENTINEL.split(target)
    expected = markers + [str(len(markers))]
    if pieces[0] or pieces[-1] or pieces[1::2] != expected:
        raise ValueError("Target needs matching spans and a final sentinel.")
    spans = pieces[2:-1:2]
    if any(not span.strip() for span in spans):
        raise ValueError("Target contains an empty span.")
    result = _SENTINEL.sub(lambda match: spans[int(match[1])], source)
    if "<" in result or ">" in result:
        raise ValueError("Unexpected markup in phone data.")
    return result


def read_pairs(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.reader(stream, strict=True), 1):
            if len(row) != 2:
                raise ValueError(f"Row {line}: expected two CSV columns.")
            try:
                reconstruct(*row)
            except ValueError as error:
                raise ValueError(f"Row {line}: {error}") from error
            yield tuple(row)
