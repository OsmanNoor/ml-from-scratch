import numpy as np

def predict_vec(x, w, b):
    x=np.asarray(x)
    w=np.atleast_1d(np.asarray(w))
    if x.ndim==1:
        x=x.reshape(-1,1)
    y=x@w+b
    return y

def compute_cost_vec(x, y, w, b, lam=0.0):
    x=np.asarray(x)
    y=np.asarray(y)
    w=np.atleast_1d(np.asarray(w))
    if x.ndim==1:
        x=x.reshape(-1,1)
    m,n=x.shape
    err=predict_vec(x, w, b)-y
    total_cost=np.sum(err**2)/(2*m)
    total_cost+=np.sum(w**2)*(lam)/(2*m)
    return total_cost

def compute_gradient_vec(x, y, w, b, lam=0.0):
    x=np.asarray(x)
    y=np.asarray(y)
    w=np.atleast_1d(np.asarray(w))
    if x.ndim==1:
        x=x.reshape(-1,1)
    m,n=x.shape
    dj_db=0
    dj_dw=np.zeros(n)
    err=x@w+b-y
    dj_db+=np.sum(err)/m
    dj_dw=x.T@err
    dj_dw/=m
    dj_dw+=w*lam/m
    return dj_dw, dj_db

def gradient_descent_vec(x, y, w_in, b_in, alpha, num_iters, lam=0.0):
    j_history=[]
    x=np.asarray(x, dtype=float)
    if x.ndim==1:
        x=x.reshape(-1,1)
    w_in=np.atleast_1d(np.asarray(w_in, dtype=float))
    b_in=float(b_in)
    y=np.asarray(y, dtype=float)
    for i in range(num_iters):
        dj_dw, dj_db=compute_gradient_vec(x, y, w_in, b_in, lam)
        w_in=w_in-alpha*dj_dw
        b_in=b_in-alpha*dj_db
        j_history.append(compute_cost_vec(x, y, w_in, b_in, lam))
    return w_in, b_in, j_history