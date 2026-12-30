import numpy as np
import matplotlib.pyplot as plt
import scipy as sc
from bruker_io import read_params, read_raw
import sigpy as sp
from bruker_io import read_params, read_raw
from RecoFunctions import upsample_spokes, common_point, k0_per_spoke

"""

Definitions

"""

def upsample_spokes(y, Uf):
    """band-limited upsampling along axis 0 (zero padding of the FT)"""
    Ns = y.shape[0]
    L  = Ns * Uf
    Y  = np.fft.fftshift(np.fft.fft(y, axis=0), axes=0)          # X(f), f = -Ns/2 ... Ns/2-1
    P  = np.zeros((L,) + y.shape[1:], dtype=complex)
    s  = L//2 - Ns//2                                             # frequency 0 stays in place
    P[s:s+Ns] = Y                                                 # P(f): X(f) in the middle, zeros outside
    return np.fft.ifft(np.fft.ifftshift(P, axes=0), axis=0) * Uf  # u(m) on the fine grid

"""

Import files and get the parameters that are required for reconstruction

"""

path = "E7"      # change for later implementation at DPZ if translation too difficult    

meth = read_params(f'{path}/method')
acqp = read_params(f'{path}/acqp')

k0 = read_raw('E7/rawdata.job0', meth)          # (128, 2, 10, 201): Samples, Coils, Echoes, Spokes; change for CEST in bruker_io

job0_number_samples, job0_number_coils, job0_number_echoes, job0_number_spokes = np.shape(k0)[0], np.shape(k0)[1], np.shape(k0)[2], np.shape(k0)[3]

"""

Coil combination + sorting angles

"""

i = np.arange(job0_number_spokes)

if meth['AngleMode'] in ('GoldenAngle', 'GoldenAngleCont'):
    job0_angleList = np.mod(i * np.pi * (np.sqrt(5) - 1) / 2, 2*np.pi)   # wie SetProj
else:
    job0_angleList = 2*np.pi * i / job0_number_spokes

rad = np.arange(job0_number_samples) - job0_number_samples//2    # 128 values, centre at 64

def coord_for(echo):
    if echo % 2 == 0:
        prefactor = 1
    else: 
        prefactor = -1.0          # bipolar: echoes 2, 4, ... run backwards
    return np.stack([prefactor*rad[None,:]*np.cos(job0_angleList)[:,None],
                     prefactor*rad[None,:]*np.sin(job0_angleList)[:,None]], -1)      # (Np, Ns, 2)

dcf = np.abs(rad).astype(float); dcf[dcf == 0] = 0.25             # ramp; or:
# dcf = mr.pipe_menon_dcf(coord_for(0), img_shape=(N, N), max_iter=30)

def recon(echo):
    ksp = k0[:, :, echo, :].transpose(1, 2, 0)                            # (Nc, Np, Ns)
    img = sp.nufft_adjoint(ksp * dcf, coord_for(echo),
                           oshape=(job0_number_coils, job0_number_samples, job0_number_samples), oversamp=2.0, width=4)  # Kaiser-Bessel
    return np.sqrt(np.sum(np.abs(img)**2, axis=0))                # RSS over coils

images = np.stack([recon(e) for e in range(job0_number_echoes)]) 

Ne = images.shape[0]
fig, ax = plt.subplots(2, 5, figsize=(12, 5))
vmax = np.percentile(images[0], 99.5)                  # same scale for all -> T2* decay visible
for e, a in enumerate(ax.flat):
    a.imshow(images[e], cmap='gray', origin='lower', vmin=0, vmax=vmax)
    a.set_title(f'Echo {e+1}'); a.axis('off')
plt.tight_layout()
plt.savefig('echoes.png', dpi=200)                     # save as a file
plt.show()

# ich liebe Jonna