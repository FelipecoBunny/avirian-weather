"""Standalone CLI validator for CI double-check before GitHub Pages upload.

Run from the repository root:
    python -m avw.validate site/v1
"""

from __future__ import annotations

import argparse
import sys

from avw.validate.validator import ValidationError, validate_site_v1


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a published site/v1/ directory.")
    parser.add_argument("v1_dir", nargs="?", default="site/v1")
    parser.add_argument("--schemas-dir", default="schemas")
    args = parser.parse_args()

    try:
        validate_site_v1(args.v1_dir, schemas_dir=args.schemas_dir)
    except ValidationError as exc:
        print(f"[avw.validate] FAILED: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"[avw.validate] OK — {args.v1_dir} passed all JSON Schema & physical invariants.")


if __name__ == "__main__":
    main()
