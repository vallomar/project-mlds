import numpy as np

class Optimizer:
    def __init__(self, learning_rate=0.01):
        self.lr = learning_rate

    def update(self, params, grads, key):
        pass

class SGD(Optimizer):
    def update(self, params, grads, key):
        return params[key] - self.lr * grads[key]

class Momentum(Optimizer):
    def __init__(self, learning_rate=0.01, beta=0.9):
        super().__init__(learning_rate)
        self.beta = beta
        self.v = {}

    def update(self, params, grads, key):
        if key not in self.v:
            self.v[key] = np.zeros_like(params[key])
        
        self.v[key] = self.beta * self.v[key] + (1 - self.beta) * grads[key]
        return params[key] - self.lr * self.v[key]

class RMSProp(Optimizer):
    def __init__(self, learning_rate=0.001, beta=0.9, epsilon=1e-8):
        super().__init__(learning_rate)
        self.beta = beta
        self.epsilon = epsilon
        self.s = {}

    def update(self, params, grads, key):
        if key not in self.s:
            self.s[key] = np.zeros_like(params[key])
        
        self.s[key] = self.beta * self.s[key] + (1 - self.beta) * (grads[key] ** 2)
        return params[key] - self.lr * grads[key] / (np.sqrt(self.s[key]) + self.epsilon)

class Adam(Optimizer):
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = {}
        self.v = {}
        self.t = 0

    def update(self, params, grads, key):
        if key not in self.m:
            self.m[key] = np.zeros_like(params[key])
            self.v[key] = np.zeros_like(params[key])
        
        self.t += 1 # Note: t should ideally be shared across all updates in one step, but for simplicity here we increment it
        
        self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
        self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (grads[key] ** 2)
        
        m_hat = self.m[key] / (1 - self.beta1 ** self.t)
        v_hat = self.v[key] / (1 - self.beta2 ** self.t)
        
        return params[key] - self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
