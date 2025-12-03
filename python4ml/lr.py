import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("Salary_dataset.csv", index_col=0)

x = df["YearsExperience"].values
y = df["Salary"].values

x_mean = np.mean(x)
y_mean = np.mean(y)

num = np.sum((x-x_mean)*(y-y_mean))
den = np.sum((x-x_mean)**2)

m = num/den
c = y_mean - m*x_mean

y_pred = m*x + c
num = int(input("Enter YOE : "))
print("Predicted salary=",m*num+c)

plt.scatter(x,y,color = "red")
plt.plot(x,y_pred)
plt.show()
