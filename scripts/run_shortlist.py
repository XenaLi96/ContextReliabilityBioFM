"""Freeze choices without loading benchmark predictions."""
import fcntl
import json
import time

import torch

from shortlist import pilot
from shortlist_data import (cli, inventory, inputs, folds, deployment, fingerprint,
                            stem, SEEDS)
from run_paper_projection import sha
import shortlist


def main(args):
    torch.set_num_threads(2)
    folder = args.out/"pilots"
    folder.mkdir(exist_ok=True, parents=True)
    for r in inventory(args).values():
        m, x = inputs(args, r)
        for seed in (SEEDS if r.split == "cv" else SEEDS[:1]):
            for j, src, _, _ in folds(args, r, m, seed):
                name = stem(r, j, seed)
                dest = folder/(name+".json")
                if dest.exists():
                    continue
                with dest.with_suffix(".lock").open("a") as fd:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if dest.exists():
                        continue
                    sub, z = m.iloc[src], x[src]
                    dep = deployment(r.axis, r.split == "cv")
                    start = time.monotonic()
                    plan = pilot(z, sub, r.axis, dep)
                    torch.cuda.synchronize()
                    plan.update(seconds=time.monotonic()-start, gpu=torch.cuda.get_device_name(),
                                source=fingerprint(z, sub, r.axis), code=sha(shortlist.__file__),
                                name=name, deployment=dep)
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_text(json.dumps(plan, allow_nan=False, indent=2))
                    tmp.replace(dest)
                    print(name, plan["n_fit"], len(plan["metrics"]), plan["choice"], flush=True)


if __name__ == "__main__":
    main(cli().parse_args())
