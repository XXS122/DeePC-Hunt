"""
System registry for the DeePC-Hunt comparison study.

Each entry returns a dict with the *discrete-time* state-space matrices plus the
Hankel / horizon parameters and cost weights, all matching the user's MATLAB
experiment so the comparison is fair.

    A, B, C, D : discrete-time state-space matrices
    Ts         : sampling period
    Tini, N    : DeePC past / future horizons
    T          : data length used to build the Hankel matrices
    u_amp      : PE excitation amplitude, input ~ Uniform(-u_amp, u_amp)
    q          : diagonal of output cost Q (length p)
    r          : diagonal of input  cost R (length m)
"""

import numpy as np
from scipy.signal import cont2discrete


def _twocart():
    # TwoCart: 4th-order SISO. Continuous model -> ZOH discretisation at Ts=0.1.
    # output = 3rd state (C = [0 0 1 0]).
    Ts = 0.1
    A0 = np.array([[0.,  1.,  0.,  0.],
                   [-2., 0.,  2.,  0.],
                   [0.,  0.,  0.,  1.],
                   [20., 0., -20., 0.]])
    B0 = np.array([[0.], [1.], [0.], [0.]])
    C  = np.array([[0., 0., 1., 0.]])
    D  = np.zeros((1, 1))
    Ad, Bd, Cd, Dd, _ = cont2discrete((A0, B0, C, D), Ts, method='zoh')
    return dict(name='twocart', A=Ad, B=Bd, C=Cd, D=Dd, Ts=Ts,
                Tini=50, N=20, T=250, u_amp=1.0,
                q=np.array([200.0]),          # Q = 200 (scalar)
                r=np.array([1.0]))            # R = 1


def _fourtank():
    # FourTank: 4th-order MIMO (2-in / 2-out). Already discrete (Ts=1) -> use directly.
    Ts = 1.0
    A = np.array([[0.921, 0.,    0.041, 0.   ],
                  [0.,    0.918, 0.,    0.033],
                  [0.,    0.,    0.924, 0.   ],
                  [0.,    0.,    0.,    0.937]])
    B = np.array([[0.017, 0.001],
                  [0.001, 0.023],
                  [0.,    0.061],
                  [0.072, 0.   ]])
    C = np.array([[1., 0., 0., 0.],
                  [0., 1., 0., 0.]])
    D = np.zeros((2, 2))
    return dict(name='fourtank', A=A, B=B, C=C, D=D, Ts=Ts,
                Tini=20, N=30, T=400, u_amp=1.0,
                q=np.array([3.0, 3.0]),       # Q = diag([3, 3])
                r=np.array([0.01, 0.01]))     # R = diag([0.01, 0.01])


SYSTEMS = {'twocart': _twocart, 'fourtank': _fourtank}


def get_system(name):
    return SYSTEMS[name]()
