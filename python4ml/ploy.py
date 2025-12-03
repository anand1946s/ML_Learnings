import matplotlib.pyplot as plt
import numpy as np

x = np.array([2023,2024,2025,2026])

y = np.array([15,25,30,20])

z = np.array([5,7,3,7])


plt.plot(x,y,marker = "o",markersize = "1",linestyle = "dashed",color = "#1c5bfc")

plt.plot(x,z)

plt.show()