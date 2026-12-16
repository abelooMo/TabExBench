"""Evaluate one local checkpoint separately from the published leaderboard."""
import argparse
from pathlib import Path

from bench import main


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['tabicl', 'tabpfn'])
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error('Provide a local regression checkpoint')
    if args.output.exists():
        parser.error('Choose a new directory to protect existing results')
    options = dict(model_path=str(args.checkpoint.resolve()), device=args.device,
                   random_state=42, n_estimators=8)
    if args.model == 'tabicl':
        from tabicl import TabICLRegressor as Regressor
        options['allow_auto_download'] = False
    else:
        from tabpfn import TabPFNRegressor as Regressor
    main(lambda: {args.model: Regressor(**options)}, args.output)


if __name__ == '__main__':
    run()
