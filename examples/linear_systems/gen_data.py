"""
Generate persistently-exciting I/O data for the Hankel matrices.

Input is independent uniform white noise per channel:  u ~ Uniform(-u_amp, u_amp)
(matching the user's MATLAB data-collection). Saves clean ud/yd CSVs and the true
state trajectory (xd.npy) so the closed-loop trainer can reset the simulator to a
state consistent with each sampled initial window.

Convention (advance, then measure) is identical to deepc_hunt.dynamics.LinearSystem:
    x_{k+1} = A x_k + B u_k ;  y_k = C x_{k+1} + D u_k
"""

import argparse
import os
import numpy as np
from systems import get_system


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', required=True, choices=['twocart', 'fourtank'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--outdir', default='data')
    a = ap.parse_args()
    np.random.seed(a.seed)

    s = get_system(a.system)
    A, B, C, D = s['A'], s['B'], s['C'], s['D']
    T, amp = s['T'], s['u_amp']
    n, m, p = A.shape[0], B.shape[1], C.shape[0]

    U = np.random.uniform(-amp, amp, size=(T, m))   # Uniform(-1, 1), independent per channel
    X = np.zeros((T, n))
    Y = np.zeros((T, p))
    x = np.zeros(n)
    for k in range(T):
        x = A @ x + B @ U[k]
        X[k] = x
        Y[k] = C @ x + D @ U[k]

    os.makedirs(a.outdir, exist_ok=True)
    base = os.path.join(a.outdir, a.system)
    np.savetxt(base + '_ud.csv', U, delimiter=',')
    np.savetxt(base + '_yd.csv', Y, delimiter=',')
    np.save(base + '_xd.npy', X)

    L = s['Tini'] + s['N'] + p
    print(f"[{a.system}] n={n} m={m} p={p} T={T} Ts={s['Ts']} Tini={s['Tini']} N={s['N']}")
    print(f"  PE check Hankel order L=Tini+N+p={L} -> rows=m*L={m * L}, cols=T-L+1={T - L + 1}")
    print(f"  Willems bound: need T >= (m+1)*L-1 = {(m + 1) * L - 1}  (have T={T})")
    print(f"  saved: {base}_ud.csv, {base}_yd.csv, {base}_xd.npy")


if __name__ == '__main__':
    main()
