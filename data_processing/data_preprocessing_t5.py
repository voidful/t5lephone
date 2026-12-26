"""Stream one reproducible T5 pair per nonblank line without downloading a model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import islice
import os
from pathlib import Path
import sys
import tempfile

if __package__ in (None, ""):  # Also allow running the documented script from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from telephone import Telephonemizer
from telephone.masking import encode_line, make_pair, reconstruct


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="UTF-8 file, one example per line")
    parser.add_argument("--input-format", choices=("ipa", "text", "code"), default="ipa",
                        help="Space-separated IPA, English via eSpeak or compact character codes")
    parser.add_argument("--output_name", type=Path, default=Path("t5_pairs.csv"))
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing a previous output")
    parser.add_argument("--total_mask_prob", "--mask_prob", default=.15, type=float,
                        help="Fraction of units to mask, between 0 and 1")
    parser.add_argument("--poisson_lam", default=3, type=float, help="Poisson span length parameter")
    parser.add_argument("--worker", default=1, type=int, help="Parallel masking workers (default 1)")
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args(argv)
    if not 0 < args.total_mask_prob < 1:
        parser.error("--mask_prob must be between 0 and 1 (exclusive)")
    if not 0 < args.poisson_lam <= 1000000:
        parser.error("--poisson_lam must be positive and at most 1000000")
    if args.worker < 1 or args.seed < 0:
        parser.error("--worker must be positive and --seed non-negative")
    if args.data.resolve() == args.output_name.resolve():
        parser.error("Output must be separate from --data.")
    if args.output_name.exists() and not args.overwrite:
        parser.error("Output exists. Choose a new path or pass --overwrite.")
    return args


def examples(stream, kind):
    converter = Telephonemizer(False) if kind == "text" else None
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            if kind == "text":
                line = " ".join(converter.text_phones(line))
            if kind == "code":
                units = list(line.strip())
                if any(c.isspace() or c in "<>" for c in units):
                    raise ValueError("Compact codes cannot contain spaces or markup.")
            else:
                units = encode_line(line)
        except ValueError as error:
            raise ValueError(f"Line {number}: {error}") from error
        yield number, units


def write_csv(args):
    import numpy as np

    def mask(item):
        number, units = item
        rng = np.random.default_rng([args.seed, number])
        pair = make_pair(units, rng, args.total_mask_prob, args.poisson_lam)
        if reconstruct(*pair) != "".join(units):
            raise ValueError(f"Line {number}: failed to preserve the phone sequence.")
        return pair

    count = 0
    destination = args.output_name
    with args.data.open(encoding="utf-8-sig") as source, ThreadPoolExecutor(args.worker) as pool:
        rows = examples(source, args.input_format)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=destination.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with tmp.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output, lineterminator="\n")
                while batch := list(islice(rows, 256)):
                    pairs = map(mask, batch) if args.worker == 1 else pool.map(mask, batch)
                    writer.writerows(pairs)
                    count += len(batch)
            if not count:
                raise ValueError("No nonblank examples found.")
            if args.overwrite:
                os.replace(tmp, destination)
            else:
                os.link(tmp, destination)
        finally:
            tmp.unlink(missing_ok=True)
    return count


def main(argv=None):
    args = parse_args(argv)
    try:
        count = write_csv(args)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        raise SystemExit(f"Cannot prepare training pairs: {error}") from error
    print(f"Wrote {count} verified pairs to {args.output_name} (seed={args.seed}).")


if __name__ == "__main__":
    main()
