"""
Tune DeePC regularisers (lam_g1, lam_g2, lam_y) with DeePC-Hunt on a user system.

- System matrices / horizons / cost weights come from systems.py (match MATLAB).
- Measurement noise is Uniform(-noise, noise) (== MATLAB  y + An*2*(rand-0.5)),
  injected both into the Hankel data and into the closed-loop simulator.
- The closed-loop rollout uses a stateful simulator (LinearSystem) so that output
  dim p < state dim n works correctly. The simulator is reset every episode to the
  true state consistent with the sampled initial (u_ini, y_ini) window.
- Tuned hyperparameters are written to results/hyperparams_<sys>_noise<level>_seed<seed>.csv
  (long format, plus the fixed q/r), ready to load in MATLAB.
"""

import argparse
import os
import csv
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from deepc_hunt import DeePC
from deepc_hunt.dynamics import LinearSystem
from deepc_hunt.utils import episode_loss, Projection
from systems import get_system


def _sample_init(ud, yd, xd, Tini, m, p, nb, device):
    """Sample nb initial windows from data + the consistent true state to reset the sim."""
    T = ud.shape[0]
    idx = np.random.randint(0, T - Tini, size=nb)
    u_ini = np.stack([ud[i:i + Tini].reshape(Tini * m) for i in idx])
    y_ini = np.stack([yd[i:i + Tini].reshape(Tini * p) for i in idx])
    x0 = np.stack([xd[i + Tini - 1] for i in idx])   # state at the end of the history window
    t = lambda arr: torch.tensor(arr, dtype=torch.float32, device=device)
    return t(u_ini), t(y_ini), t(x0)


def train_linear(controller, env, ud, yd, xd, epochs, time_steps, device, lr):
    m, p = controller.m, controller.p
    Tini, N, nb = controller.Tini, controller.N, controller.n_batch
    opt = optim.Rprop(controller.parameters(), lr=lr, step_sizes=(1e-3, 1e2))
    proj = Projection(lower=1e-5, upper=1e5)
    uref = torch.zeros(m, device=device).repeat(nb, N)
    yref = torch.zeros(p, device=device).repeat(nb, N)

    pbar = tqdm(range(epochs), ncols=110)
    for _ in pbar:
        u_ini, y_ini, x0 = _sample_init(ud, yd, xd, Tini, m, p, nb, device)
        env.reset(x0)
        uT, yT = u_ini.clone(), y_ini.clone()
        Y = torch.empty(nb, 0, p, device=device)
        U = torch.empty(nb, 0, m, device=device)
        for _ in range(time_steps):
            action = controller(uref=uref, yref=yref, u_ini=u_ini, y_ini=y_ini)[0][:, :m]
            obs = env(action)                                   # stateful one-step simulation
            Y = torch.cat((Y, obs.unsqueeze(1) - yref[:, :p].unsqueeze(1)), dim=1)
            U = torch.cat((U, action.unsqueeze(1) - uref[:, :m].unsqueeze(1)), dim=1)
            uT = torch.cat((uT, action), 1)
            yT = torch.cat((yT, obs), 1)
            y_ini = yT[:, -p * Tini:]
            u_ini = uT[:, -m * Tini:]
        loss = episode_loss(Y=Y, U=U, controller=controller)
        opt.zero_grad()
        loss.backward(retain_graph=True)
        opt.step()
        controller.apply(proj)
        pbar.set_description(', '.join(f'{k}:{v.data.flatten()[0]:.4g}'
                                       for k, v in controller.named_parameters()))
    return {k: v.detach().cpu().numpy().flatten() for k, v in controller.named_parameters()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', required=True, choices=['twocart', 'fourtank'])
    ap.add_argument('--noise', type=float, default=1e-2)     # An in {1e-3, 1e-2, 1e-1}
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--time_steps', type=int, default=15)    # rollout length; bigger = more RAM
    ap.add_argument('--n_batch', type=int, default=1)        # >1 improves gradient but costs RAM/time
    ap.add_argument('--lr', type=float, default=0.05)        # Rprop initial step size
    ap.add_argument('--lam_g1', type=float, default=1.0)     # regulariser initial values
    ap.add_argument('--lam_g2', type=float, default=1.0)
    ap.add_argument('--lam_y', type=float, default=10.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--datadir', default='data')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    s = get_system(a.system)
    A, B, C, D = s['A'], s['B'], s['C'], s['D']
    Tini, N = s['Tini'], s['N']
    n, m, p = A.shape[0], B.shape[1], C.shape[0]

    base = os.path.join(a.datadir, a.system)
    ud = np.genfromtxt(base + '_ud.csv', delimiter=',').reshape(-1, m)
    yd = np.genfromtxt(base + '_yd.csv', delimiter=',').reshape(-1, p)
    xd = np.load(base + '_xd.npy')
    # measurement noise Uniform(-An, An)  ==  MATLAB  y + An*2*(rand-0.5)
    yd = yd + (np.random.rand(*yd.shape) * 2 - 1) * a.noise

    q = torch.tensor(s['q'], dtype=torch.float32)
    r = torch.tensor(s['r'], dtype=torch.float32)
    # Loose box (~unconstrained regulation). Set to your real limits if the study uses them.
    y_hi = np.kron(np.ones(N), np.full(p, 1e3)); y_lo = -y_hi
    u_hi = np.kron(np.ones(N), np.full(m, 1e3)); u_lo = -u_hi

    controller = DeePC(
        ud=ud, yd=yd, u_constraints=(u_lo, u_hi), y_constraints=(y_lo, y_hi),
        Tini=Tini, N=N, m=m, p=p, n_batch=a.n_batch, device=device,
        linear=False, stochastic_y=True, stochastic_u=False, q=q, r=r,
    ).to(device)
    controller.initialise(lam_g1=a.lam_g1, lam_g2=a.lam_g2, lam_y=a.lam_y)

    env = LinearSystem(A, B, C, D, obs_noise=a.noise, process_noise=0.0, device=device).to(device)

    params = train_linear(controller, env, ud, yd, xd,
                          epochs=a.epochs, time_steps=a.time_steps, device=device, lr=a.lr)

    os.makedirs(a.out, exist_ok=True)
    tag = f'{a.system}_noise{a.noise:g}_seed{a.seed}'
    path = os.path.join(a.out, f'hyperparams_{tag}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['system', 'noise', 'Tini', 'N', 'seed', 'param', 'index', 'value'])
        for k, v in params.items():
            for i, val in enumerate(v):
                w.writerow([a.system, a.noise, Tini, N, a.seed, k, i, float(val)])
        for k, vec in [('q', s['q']), ('r', s['r'])]:   # also export fixed cost weights
            for i, val in enumerate(vec):
                w.writerow([a.system, a.noise, Tini, N, a.seed, k, i, float(val)])
    print('Saved tuned hyperparameters ->', path)
    print(params)


if __name__ == '__main__':
    main()
