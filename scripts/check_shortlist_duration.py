"""Post-hoc check: keep the same validation split and change only pilot length."""
from copy import copy
import json

import torch

from paper_projection_fit import train
from shortlist import pilot
from shortlist_data import cli, inventory, inputs, folds, fingerprint, deployment, SEEDS, stem


def full_fit(a, b, m, axis, method, seed, cfg, legacy):
    longer = copy(cfg)
    longer.epochs = 20
    return train(a, b, m, axis, method, seed, longer, legacy)


def main(args):
    torch.set_num_threads(2)
    folder = args.out/"duration"
    folder.mkdir(exist_ok=True, parents=True)
    for key in ("paper08", "paper09", "paper11", "paper12"):
        r = inventory(args)[key]
        m, x = inputs(args, r)
        for j, src, _, _ in folds(args, r, m, SEEDS[0]):
            name = stem(r, j, SEEDS[0])
            short = json.loads((args.out/"pilots"/(name+".json")).read_text())
            assert fingerprint(x[src], m.iloc[src], r.axis) == short["source"]
            plan = pilot(x[src], m.iloc[src], r.axis, deployment(r.axis), fitter=full_fit)
            plan["pilot_epochs"] = 20
            for field in ("n", "n_fit", "n_val", "bins", "rank"):
                assert short[field] == plan[field]
            assert set(short["metrics"]) == set(plan["metrics"])
            with (folder/(name+".json")).open("x") as f:
                json.dump(plan, f, allow_nan=False)
            print(name, short["choice"], plan["choice"], flush=True)


if __name__ == "__main__":
    main(cli().parse_args())
