# AUTHOR    : M. MIKALSEN
# USED ON   : INTELLIGENT GRASPING COURSE PROJECT, EECE 5644, FALL 2026
# CREATED   : DEC. 2026

import numpy as np

def lift(x):
    """
    input   x   : list of integers
    output  xp  : lifted list of input integers
    """
    # x = np.array(x)
    N = x.size
    xp = np.array([])
    for i in range(0,N):
        for j in range(0,N):
            if (i > j):
                xp = np.hstack((xp,x[i]*x[j]))
    xp = np.append(x,xp)
    return xp

def liftDataset(X):
    """
    input   X   : array of integers
    output  Xp  : lifted array of input integers
    """
    # X = np.array(X)
    Nrows = np.size(X,axis=0)
    Xp = lift(X[0,:])
    for i in range(1,Nrows):
        Xp = np.vstack([Xp,lift(X[i,:])])
    return Xp