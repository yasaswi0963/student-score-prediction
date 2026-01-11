import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("data.csv")

plt.scatter(data['Hours_Studied'], data['Score'])
plt.xlabel("Hours Studied")
plt.ylabel("Score")
plt.title("Hours Studied vs Score")
plt.show()
