"""Cycle-8 pretrain; paired post-training snapshots, common evaluation noise."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from .swiss import DEVICE, ROOT, DriftNet, net, simulate, train

OUT = Path('posttraining/results/swiss_cycle8_multiseed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--cycles', type=int, default=12)
    parser.add_argument('--each-cycle', action='store_true')
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--save-clouds', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile('DSBM_Brownian_SwissRoll_ColorMNIST.zip') as archive:
        def array(split, key):
            data = np.load(io.BytesIO(archive.read(ROOT + f'data/swiss_{split}.npz')))
            return torch.tensor(data[key], dtype=torch.float32, device=DEVICE)
        source = array('train', 'source')
        starts = array('test', 'marginal_x').repeat_interleave(4, 0)
        state = torch.load(io.BytesIO(archive.read(ROOT+'results/swiss/cycle_8.pt')),
                           weights_only=True, map_location='cpu')
    assert state['cycle'] == 8 and state['config']['variance'] == [1, 1]
    models = []
    for direction in ['forward', 'backward']:
        model = DriftNet(state['config']['width'])
        model.load_state_dict(state[direction])
        models.append(model.to(DEVICE).eval().requires_grad_(False))

    def evaluate(control, label):
        torch.manual_seed(3091)
        x = torch.cat([simulate(models[0], control, part, 256)[:, -1]
                       for part in starts.split(512)]).cpu().numpy()
        assert np.isfinite(x).all()
        if args.save_clouds:
            np.save(out/(label + '.npy'), x)
        return x[:, 0]

    if args.save_clouds:
        np.save(out/'starts.npy', starts[::4].cpu().numpy())
    base = evaluate(None, 'baseline').astype(float)
    reference = dict(right=float(np.mean(base > 0)),
                     tilted=float(np.average(base > 0, weights=np.exp(base))))
    (out/'reference.json').write_text(json.dumps(reference, indent=2))
    with (out/'runs.csv').open('w', newline='') as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(['method','seed','cycle','right','total'])
        for seed in range(1, args.seeds + 1):
            for method in ['TSBM','cLV','cTB']:
                snapshots = {}
                def save(cycle, control):
                    if args.each_cycle or cycle in (6,12,args.cycles):
                        snapshots[cycle] = {k:v.detach().cpu().clone() for k,v in control.state_dict().items()}
                train(method, *models, source, save, seed=seed, cycles=args.cycles)
                for cycle, weights in snapshots.items():
                    ctrl = net(3,2)
                    ctrl.load_state_dict(weights)
                    x = evaluate(ctrl, f'{method}_{seed}_{cycle}')
                    writer.writerow([method,seed,cycle,int((x>0).sum()),len(x)])
                    fp.flush()


if __name__ == '__main__':
    main()
