import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Titanic-Dataset.csv")


df["Sex"] = df["Sex"].map({"male":0,"female":1})
df["Age"] = df["Age"].fillna(df["Age"].median())


x = df[["Sex","Pclass","Age"]]
y = df[["Survived"]]

x = (x-x.mean())/x.std()


X = x.values
Y = y.values.reshape(-1,1)

bias = np.ones((X.shape[0], 1))
Xb = np.hstack((bias, X))

beta = np.zeros((4, 1)) 

losses = []

def sigmoid(z):
    return 1/(1+np.exp(-z))


lr = 0.5
epochs = 1000

for epoch in range(epochs):

    
    z = Xb @ beta
    p = sigmoid(z)

    # gradient (in vctor form)
    grad = (Xb.T @ (p - Y)) / Xb.shape[0]

    
    beta = beta - lr * grad

    # calculate loss every 10 epochs
    if epoch % 10 == 0:
        loss = -np.mean(Y*np.log(p + 1e-9) + (1-Y)*np.log(1-p + 1e-9))
        losses.append(loss)

print("\nFinal learned beta values:")
print(beta)

# Make predictions
p_final = sigmoid(Xb @ beta)

# Convert probabilities to 0/1 labels
y_pred = (p_final >= 0.5).astype(int)

# Calculate accuracy
accuracy = np.mean(y_pred == Y)
print("Training Accuracy:", accuracy)


# ---- PLOT LOSS CURVE ----
plt.plot(losses)
plt.xlabel("Epochs (x10)")
plt.ylabel("Cross-entropy Loss")
plt.title("Training Loss Curve")
plt.show()


