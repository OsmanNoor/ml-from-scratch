import numpy as np

def sigmoid(z):
    z=np.clip(np.asarray(z, dtype=float), -500, 500)
    return 1/(1+1/np.exp(z))

def compute_cost(x, y, w, b, lam=0.0):
    x=np.asarray(x)
    w=np.atleast_1d(np.asarray(w))
    y=np.asarray(y, dtype=float)
    if x.ndim==1:
        x=x.reshape(-1,1)
    m,n=x.shape
    z=x@w+b
    f_wb=sigmoid(z)
    eps=1e-15
    f_safe=np.where(f_wb==0, eps, f_wb)
    f_safe=np.where(f_safe==1, 1-eps, f_safe)
    loss=-y*np.log(f_safe)-(1-y)*np.log(1-f_safe)
    total_cost=np.mean(loss)
    total_cost+=np.sum(w**2)*lam/(2*m)
    return total_cost

def predict_vec(x, w, b):
    x=np.asarray(x, dtype=float)
    w=np.atleast_1d(np.asarray(w, dtype=float))
    if x.ndim==1:
        x=x.reshape(-1,1)
    return sigmoid(x@w+b)

def compute_gradient(x, y, w_in, b_in, lam=0.0):
    y=np.asarray(y)
    x=np.asarray(x)
    if x.ndim==1:
        x=x.reshape(-1,1)
    w_in=np.atleast_1d(np.asarray(w_in))
    m,n=x.shape
    dj_db=0
    dj_dw=0
    f_wb=sigmoid(x@w_in+b_in)
    err=f_wb-y
    dj_db=np.mean(err)
    dj_dw=x.T@err/m+lam*w_in/m
    return dj_dw, dj_db  

def gradient_descent(x, y, w_in, b_in, alpha, num_iters, lam=0.0):
    j_history=[]
    for i in range(num_iters):
        dj_dw, dj_db=compute_gradient(x, y, w_in, b_in, lam)
        w_in=w_in-alpha*dj_dw
        b_in=b_in-alpha*dj_db
        j_history.append(compute_cost(x, y, w_in, b_in, lam))
    return w_in, b_in, j_history