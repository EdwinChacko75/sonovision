"""Prepare or revalidate pinned, local Ultra-NeRF simulated liver examples."""

import argparse
import json

from sonovision.data.datasets.ultra_nerf import UltraNerfDataset, prepare_examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Durable dataset directory (outside Git)")
    parser.add_argument("--source-repo", help="Local official repository at the documented pinned revision")
    parser.add_argument("--validate-only", action="store_true", help="Revalidate prepared arrays and sampling geometry")
    args = parser.parse_args()
    if args.validate_only:
        if args.source_repo is not None:
            parser.error("--source-repo and --validate-only are mutually exclusive")
        report = UltraNerfDataset(args.root).validate()
    else:
        if args.source_repo is None:
            parser.error("preparation requires --source-repo; use --validate-only for prepared data")
        report = prepare_examples(args.source_repo, args.root)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
