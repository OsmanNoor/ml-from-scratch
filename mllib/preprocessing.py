import numpy as np
def zscore_normalize(x):
    x=np.asarray(x, dtype=float)
    mu=np.mean(x, axis=0)
    sigma=np.std(x, axis=0)
    sigma_safe=np.where(sigma==0, 1.0, sigma)
    x_norm=(x-mu)/sigma_safe
    return x_norm, mu, sigma