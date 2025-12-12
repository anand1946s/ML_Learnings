import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Titanic-Dataset.csv")

df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Age"] = df["Age"].fillna(df["Age"].median())

X = df[["Sex","Pclass","Age"]]
y = df["Survived"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

def sigmoid(z):
    return 1/(1+np.exp(-z))

losses = []

model = LogisticRegression(
    solver="liblinear",      # exposes iteration steps
    max_iter=2000,
    warm_start=True          # keeps updating same model
)

for i in range(1, 200):
    model.max_iter = i
    model.fit(X_scaled, y)

    z = model.decision_function(X_scaled)
    p = sigmoid(z)

    loss = -np.mean(y*np.log(p+1e-9) + (1-y)*np.log(1-p+1e-9))
    losses.append(loss)

plt.plot(losses)
plt.xlabel("Iterations")
plt.ylabel("Cross-entropy Loss")
plt.title("Scikit-Learn Logistic Regression Loss Curve")
plt.show()
