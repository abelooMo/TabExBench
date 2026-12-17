"""Apply the same training-fold probes in the coordinates used for splitting."""
import pandas as pd
from audit import audit_training
from expanded import geometry, tables


def records():
    for name, x, y, axes in tables():
        for family, axis, side, _, tr, te, _, coords, j in geometry(x, axes):
            yield dict(family=family, dataset=name, axis=axis, side=side,
                       n_train=len(tr), n_test=len(te),
                       **audit_training(coords[tr], y[tr], j))


if __name__ == '__main__':
    pd.DataFrame(records()).to_csv('expanded_audit.csv', index=False)
