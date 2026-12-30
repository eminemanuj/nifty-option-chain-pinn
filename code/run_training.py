"""Train every network in the paper. Resumable: python run_training.py PART NPARTS OUTDIR"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import pinn_vol as p

torch.set_num_threads(1)
part, nparts, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
os.makedirs(out, exist_ok=True)
jobs = [(k, s) for s in range(3) for k in ("scaled", "lift", "plain")] + [("scaled", 3), ("scaled", 4)]
for kind, seed in jobs[part::nparts]:
    f = f"{out}/{kind}_{seed}.pt"
    if os.path.exists(f):
        continue
    net, loss, secs = p.train(kind, seed)
    torch.save(dict(net=net.state_dict(), loss=loss, secs=secs, kind=kind, seed=seed), f)
    print(kind, seed, f"{loss:.2e} {secs:.0f}s", flush=True)
