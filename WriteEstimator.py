import numpy as np
import matplotlib.pyplot as plt
import scipy as sc
import sigpy as sp
from bruker_io import read_params, read_raw
from RecoFunctions import upsample_spokes, common_point, k0_per_spoke

"""

Import files and get the parameters that are required for reconstruction

"""

path = "E7"      # change for later implementation at DPZ if translation too difficult    

meth = read_params(f'{path}/method')
acqp = read_params(f'{path}/acqp')

k1 = read_raw('E7/rawdata.job1', meth)          # (128, 2, 10, 201): Samples, Coils, Echoes, Spokes; change for CEST in bruker_io

job1_number_samples, job1_number_coils, job1_number_echoes, job1_number_spokes = np.shape(k1)[0], np.shape(k1)[1], np.shape(k1)[2], np.shape(k1)[3]

"""         Parameters         """

UpsampleFactor = 50

"""

Find common point through upsampling 
(fourier -> increase number of "in between sample points with amplitude 0 -> fourier back)

"""

k1_upsampled = upsample_spokes(k1, UpsampleFactor)




