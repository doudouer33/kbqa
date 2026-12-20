import numpy as np
from ...labels.budget import group, single, robust, bootstrap
from .check import WORK

if __name__=='__main__':
    source=np.load(WORK/'observed.npz')
    y=source['observed']
    obs=group(y)
    np.savez(WORK/'labels.npz',keys=source['keys'],singleA=single(y),A=robust(obs),soft=bootstrap(obs))
