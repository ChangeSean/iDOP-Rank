"""Rebuild the two Figure 3b networks with python -B rebuild_examples.py PATH_TO_S9."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s9", type=Path, help="Folder containing structures.py and S9_repeat_trials.csv.gz")
    args = parser.parse_args()
    folder = args.s9.resolve()
    sys.path.insert(0, str(folder))
    from structures import STREAM, PLACEMENT, model, infer, trial
    draws = pd.read_csv(folder / 'S9_repeat_trials.csv.gz', keep_default_na=False)
    seed = 210000
    result = {}
    for case, source in [('narrow', 'supplied'), ('modular', 'inferred')]:
        placement = PLACEMENT[case]
        row, = trial((seed, case, placement, source))
        ref, = draws[(draws.seed == seed) & (draws.structure == case) &
                     (draws.regime == source) & (draws.reporters == placement)].to_dict('records')
        for k in ('targets', 'idop_rank_ids', 'ppr_ids', 'symmetric_ids', 'input_ids'):
            assert str(row[k]) == str(ref[k]), (case, k, ref[k], row[k])
        W, _, _, reporters, _, X, _ = model(seed, case, placement)
        A = W != 0 if source == "supplied" else infer(X)
        stream = np.random.SeedSequence([114143, seed, STREAM[case]])
        g = np.random.default_rng(stream.spawn(4)[0])
        labels = g.permutation(80)
        if case == 'narrow':
            group = np.repeat(np.arange(4), [30, 22, 16, 12])[labels]
            assert A.sum() == 240 and not (A & (group[:, None] != group[None, :] + 1)).any()
            assert np.all(group[reporters] == 3)
        else:
            group = g.permutation(np.repeat(np.arange(4), 20))
        assert len(reporters) == 8 and A.shape == (80, 80)
        result[case+'_A'], result[case+'_L'], result[case+'_r'] = A, group, reporters
    target = Path(__file__).resolve().with_name("examples.npz")
    if target.is_file():
        with np.load(target) as stored:
            for name, data in result.items():
                np.testing.assert_array_equal(data, stored[name])
    np.savez_compressed(target, **result)
    print("Figure 3b verified against the first repeat seed in S9.")
if __name__ == '__main__':
    main()
