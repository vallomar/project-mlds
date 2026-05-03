import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import os
import joblib
import os
from src.features import extract_features
from src.optimizers import SGD, Momentum, RMSProp, Adam

class SimpleNN:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.params = {
            'W1': np.random.randn(input_dim, hidden_dim) * 0.01,
            'b1': np.zeros((1, hidden_dim)),
            'W2': np.random.randn(hidden_dim, output_dim) * 0.01,
            'b2': np.zeros((1, output_dim))
        }

    def relu(self, z):
        return np.maximum(0, z)

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X):
        z1 = np.dot(X, self.params['W1']) + self.params['b1']
        a1 = self.relu(z1)
        z2 = np.dot(a1, self.params['W2']) + self.params['b2']
        y_hat = self.softmax(z2)
        return y_hat, z1, a1

    def compute_loss(self, y_hat, y):
        m = y.shape[0]
        loss = -np.sum(y * np.log(y_hat + 1e-8)) / m
        return loss

    def backward(self, X, y, y_hat, z1, a1):
        m = X.shape[0]
        dz2 = (y_hat - y) / m
        dw2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)
        
        da1 = np.dot(dz2, self.params['W2'].T)
        dz1 = da1 * (z1 > 0)
        dw1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)
        
        return {'W1': dw1, 'b1': db1, 'W2': dw2, 'b2': db2}

    def save_weights(self, path="models/nn_weights.npz"):
        np.savez(path, W1=self.params['W1'], b1=self.params['b1'], W2=self.params['W2'], b2=self.params['b2'])
        print(f"Weights saved to {path}")

    def load_weights(self, path="models/nn_weights.npz"):
        data = np.load(path)
        self.params['W1'] = data['W1']
        self.params['b1'] = data['b1']
        self.params['W2'] = data['W2']
        self.params['b2'] = data['b2']
        print(f"Weights loaded from {path}")

def train_nn(optimizer_name="Adam", epochs=100, batch_size=64, lr=0.001):
    df = pd.read_csv("data/processed/answers_dataset.csv")
    _, X_svd = extract_features(df, train=False)
    y = df["label"].values.reshape(-1, 1)
    
    encoder = OneHotEncoder(sparse_output=False)
    y_oh = encoder.fit_transform(y)
    
    X_train, X_val, y_train, y_val = train_test_split(X_svd, y_oh, test_size=0.2, random_state=42)
    
    input_dim = X_svd.shape[1]
    hidden_dim = 64
    output_dim = y_oh.shape[1]
    
    nn = SimpleNN(input_dim, hidden_dim, output_dim)
    
    if optimizer_name == "SGD":
        opt = SGD(lr)
    elif optimizer_name == "Momentum":
        opt = Momentum(lr)
    elif optimizer_name == "RMSProp":
        opt = RMSProp(lr)
    else:
        opt = Adam(lr)
        
    history = {'loss': [], 'val_loss': [], 'acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        # Mini-batch shuffle
        idx = np.random.permutation(X_train.shape[0])
        X_shuffled = X_train[idx]
        y_shuffled = y_train[idx]
        
        epoch_losses = []
        for i in range(0, X_train.shape[0], batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            
            y_hat, z1, a1 = nn.forward(X_batch)
            loss = nn.compute_loss(y_hat, y_batch)
            grads = nn.backward(X_batch, y_batch, y_hat, z1, a1)
            
            for key in nn.params:
                nn.params[key] = opt.update(nn.params, grads, key)
            
            epoch_losses.append(loss)
            
        # Eval
        y_hat_train, _, _ = nn.forward(X_train)
        y_hat_val, _, _ = nn.forward(X_val)
        
        train_loss = nn.compute_loss(y_hat_train, y_train)
        val_loss = nn.compute_loss(y_hat_val, y_val)
        
        train_acc = np.mean(np.argmax(y_hat_train, axis=1) == np.argmax(y_train, axis=1))
        val_acc = np.mean(np.argmax(y_hat_val, axis=1) == np.argmax(y_val, axis=1))
        
        history['loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss {train_loss:.4f}, Val Acc {val_acc:.4f}")
            
    return nn, history

def compare_optimizers():
    opts = ["SGD", "Momentum", "RMSProp", "Adam"]
    results = {}
    
    plt.figure(figsize=(12, 5))
    
    for opt_name in opts:
        print(f"\nComparing {opt_name}...")
        lr = 0.01 if opt_name in ["SGD", "Momentum"] else 0.001
        nn, history = train_nn(opt_name, epochs=50, lr=lr)
        results[opt_name] = history
        
        # Save the best model (Adam)
        if opt_name == "Adam":
            nn.save_weights("models/nn_weights.npz")
        
        plt.subplot(1, 2, 1)
        plt.plot(history['loss'], label=opt_name)
        plt.title('Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        
        plt.subplot(1, 2, 2)
        plt.plot(history['val_acc'], label=opt_name)
        plt.title('Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')

    plt.subplot(1, 2, 1)
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/optimizer_comparison.png")
    plt.show()
    
    # Save best model weights (Adam usually)
    # joblib.dump(results["Adam"], "models/nn_results.pkl")

if __name__ == "__main__":
    compare_optimizers()
