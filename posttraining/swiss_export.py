"""Reproduce the seed-1 models, then validate each archived model against its published endpoints."""
import io
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from .swiss import DEVICE, ROOT, DriftNet, net, simulate, train


def main():
    out = Path('posttraining/results/swiss_clouds24')
    with ZipFile('DSBM_Brownian_SwissRoll_ColorMNIST.zip') as archive:
        def array(split, name):
            d = np.load(io.BytesIO(archive.read(ROOT + f'data/swiss_{split}.npz')))
            return torch.tensor(d[name], dtype=torch.float32, device=DEVICE)
        source = array('train', 'source')
        starts = array('test', 'marginal_x').repeat_interleave(4, 0)
        base = torch.load(io.BytesIO(archive.read(ROOT+'results/swiss/cycle_8.pt')),
                          map_location='cpu', weights_only=True)
    drifts = []
    for direction in ('forward','backward'):
        model = DriftNet(base['config']['width'])
        model.load_state_dict(base[direction])
        drifts.append(model.to(DEVICE).eval().requires_grad_(False))
    archive_path = out/'swiss_cycle24_seed1.zip'
    with ZipFile(archive_path,'w',compression=ZIP_DEFLATED) as z:
        for method in ('TSBM','cLV','cTB'):
            def save(modules):
                buf = io.BytesIO()
                torch.save(dict(method=method, seed=1, cycles=24, base_cycle=8, modules=modules),buf)
                z.writestr(method+'.pt',buf.getvalue())
            train(method, *drifts, source, seed=1, cycles=24, export=save)
    with ZipFile(archive_path) as z:
        for method in ('TSBM','cLV','cTB'):
            state = torch.load(io.BytesIO(z.read(method+'.pt')),weights_only=True,map_location='cpu')
            control = net(3,2)
            control.load_state_dict(state['modules']['control'])
            torch.manual_seed(3091)
            endpoints = torch.cat([simulate(drifts[0], control, x, 256)[:, -1]
                                   for x in starts.split(512)]).cpu().numpy()
            np.testing.assert_allclose(endpoints, np.load(out/f'{method}_1_24.npy'), atol=1e-5, rtol=1e-5)
            print(method, 'verified',len(endpoints),'endpoints')


if __name__ == '__main__':
    main()
