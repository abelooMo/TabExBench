"""Evaluate one local checkpoint separately from the published leaderboard."""
import argparse
from pathlib import Path

import hashlib
import json
from importlib.metadata import version
import pandas as pd
from bench import tables, evaluate


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['tabicl', 'tabpfn'])
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-rows', type=int, default=10000)
    parser.add_argument('--estimators', type=int, default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--expanded', action='store_true')
    modes.add_argument('--composition', action='store_true')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error('Provide a local regression checkpoint')
    if args.output.exists():
        parser.error('Choose a new directory to protect existing results')
    options = dict(model_path=str(args.checkpoint.resolve()), device=args.device,
                   random_state=42, n_estimators=args.estimators)
    if args.model == 'tabicl':
        from tabicl import TabICLRegressor as Regressor
        options['allow_auto_download'] = False
    else:
        from tabpfn import TabPFNRegressor as Regressor
    import torch
    torch.set_num_threads(2)
    args.output.mkdir(parents=True)
    meta = dict(package=args.model, version=version(args.model), torch=version('torch'),
                checkpoint=args.checkpoint.name, estimators=args.estimators,
                device=args.device, max_rows=args.max_rows,
                sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    (args.output / 'metadata.json').write_text(json.dumps(meta, indent=2))
    rows = []
    def factory():
        return {args.model: Regressor(**options)}
    if args.composition:
        from composition import run as evaluate_composition
        evaluate_composition('regression', factory, args.output / 'tasks.csv', args.max_rows)
        return
    if args.expanded:
        from expanded import run as evaluate_expanded
        evaluate_expanded(factory, args.output / 'tasks.csv', args.max_rows)
        return
    for name, x, y, axes in sorted(tables(), key=lambda t: len(t[2])):
        if len(y) > args.max_rows:
            continue
        print(name, len(y), flush=True)
        for j, axis in enumerate(axes):
            for sign in (1, -1):
                rows.extend(evaluate(name, x, y, j, axis, sign, [], factory))
        pd.DataFrame(rows).to_csv(args.output / 'tasks.csv', index=False, float_format='%.9g')


if __name__ == '__main__':
    run()
