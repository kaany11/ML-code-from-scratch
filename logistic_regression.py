import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def f_z(w, X):
    z = w[0] + w[1] * X[:, 0] + w[2] * X[:, 1]
    return sigmoid(z)

def cost_fun(w, X, Y):
    y_pred = f_z(w, X)
    return -np.mean(Y * np.log(y_pred) + (1 - Y) * np.log(1 - y_pred))

def grad_desc(w, X, Y):
    y_pred = f_z(w, X)
    err = y_pred - Y
    g = [0] * 3
    g[0] = np.mean(err)
    g[1] = np.mean(err * X[:, 0])
    g[2] = np.mean(err * X[:, 1])
    return g

def desct(w, X, Y, lr, n_iter=5000, tol=1e-10):
    w = list(w)
    for j in range(n_iter):
        g = grad_desc(w, X, Y)
        w_new = [w[i] - lr * g[i] for i in range(3)]
        if sum((w_new[i] - w[i]) ** 2 for i in range(3)) < tol:
            return w_new
        w = w_new
        if j % 500 == 0:
            print(f"iter {j}: cost = {cost_fun(w, X, Y):.4f}")
    return w
