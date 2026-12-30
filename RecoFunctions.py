import numpy as np
import matplotlib.pyplot as plt
import scipy as sc
from bruker_io import read_params, read_raw

"""

Definitions

"""

def upsample_spokes(k, Uf=50):
    """band-limited upsampling along axis 0 (zero padding of the FT)"""
    Ns = k.shape[0]
    L  = Ns * Uf
    Y  = np.fft.fftshift(np.fft.fft(k, axis=0), axes=0)          # X(f), f = -Ns/2 ... Ns/2-1
    P  = np.zeros((L,) + k.shape[1:], dtype=complex)
    s  = L//2 - Ns//2                                             # frequency 0 stays in place
    P[s:s+Ns] = Y                                                 # P(f): X(f) in the middle, zeros outside
    return np.fft.ifft(np.fft.ifftshift(P, axes=0), axis=0) * Uf  # u(m) on the fine grid

def common_point(k,Uf):
    k_number_samples = k.shape[0]
    k_number_spokes  = k.shape[3]

    mean = np.mean(k,axis=3,keepdims=True)
    scatter=(np.sum(np.abs(k - mean)**2, axis=(1, 3)))/(k_number_spokes * np.sum(np.abs(mean)**2, axis=1) + 1e-10)
                              
    return (10 * Uf + np.argmin(scatter[10 * Uf:k_number_samples - 9 * Uf], axis=0)) / Uf   

def k0_per_spoke(k, Uf, k0c, search_half=4, outlier_tol=1):
    k_number_samples = k.shape[0]
    k_number_spokes  = k.shape[3]
    pos = np.arange(k_number_samples) / Uf                                      # 

    mean = (np.sum(k, axis=3, keepdims=True) - k) / (k_number_spokes - 1)        # 
    scatter = np.sum(np.abs(k - mean)**2, axis=1) / \
        (np.sum(np.abs(mean)**2, axis=1) + 1e-30)                   # 

    win = np.abs(pos[:, None] - k0c[None, :]) <= search_half     # 
    scatter[~win, :] = np.inf                                          # 

    k0s = pos[np.argmin(scatter, axis=0)]                              # 

    med = np.median(k0s, axis=1, keepdims=True)                  # 
    k0s[np.abs(k0s - med) > outlier_tol] = np.nan
    return k0s

def ring_fit_S(k0s, ang_deg, Ns, min_spokes=6, max_res=0.35):
    """k0s: (Ne, nS) from k0_per_spoke (0-based, NaN = outlier) -> S (Ne, 3) = Sx, Sy, Sxy in samples."""
    c   = Ns // 2                                   # 0-based centre (= floor(Ns/2)+1 in MATLAB)
    th  = np.deg2rad(np.asarray(ang_deg, float))
    A   = np.stack([np.cos(th)**2, np.sin(th)**2, np.sin(2*th)], axis=-1)   # (nS, 3)

    Ne  = k0s.shape[0]
    S   = np.full((Ne, 3), np.nan)
    res = np.full(Ne, np.nan)
    for e in range(Ne):                             # every echo separately (bipolar!)
        d  = k0s[e] - c                             # Δk_s
        ok = ~np.isnan(d)                           # drop outliers
        if ok.sum() < min_spokes:
            continue
        s, *_  = np.linalg.lstsq(A[ok], d[ok], rcond=None)
        res[e] = np.sqrt(np.mean((A[ok] @ s - d[ok])**2))    # RMS residual
        if res[e] <= max_res:
            S[e] = s
    return S, res