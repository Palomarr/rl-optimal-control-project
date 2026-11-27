"""Find the first span of layout indices on which the challenge generator never fails."""
import argparse
import json
import sys

from dreamnav import layouts
from dreamnav.config import layout_seed


def first_generable_span(split, start, count, search, generate=None):
    generate = generate or layouts.challenge_layout
    run_start, failed, index = start, [], start
    while True:
        if run_start > start + search:
            return None, failed
        if index - run_start == count:
            return run_start, failed
        try:
            generate(layout_seed(split, index))
        except RuntimeError:
            failed.append(index)
            run_start = index + 1
        index += 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--search", type=int, default=10000)
    args = parser.parse_args(argv)
    span_start, failed = first_generable_span(args.split, args.start, args.count, args.search)
    print(json.dumps({"split": args.split, "start": args.start, "count": args.count, "span_start": span_start,
                      "failed": failed}))
    return 1 if span_start is None else 0


if __name__ == "__main__":
    sys.exit(main())
