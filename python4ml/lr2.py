import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Salary_dataset.csv",index_col =0)
x = df["YearsExperience"].values
y = df["Salary"].values


X = np.column_stack((np.ones(len(x)), x))


Y = y.reshape(-1,1)

Xt = X.T
A = Xt@X
A_inv = np.linalg.inv(A)

B = Xt@Y
beta = A_inv @ B

c = beta[0][0]
m = beta[1][0]

print("slope = ",m)
print("bias = ",c)

y_pred = m * x + c

# Plot actual data points
plt.scatter(x, y, color='red', label='Actual Data')

# Plot regression line
plt.plot(x, y_pred, color='blue', label='Regression Line')

plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.legend()
plt.show()