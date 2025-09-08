import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("dht11data.csv")
df.columns = df.columns.str.strip().str.lower() 

#whole dataset
X = df["temperature"].to_numpy().reshape(-1, 1)
y = df["humidity"].to_numpy()

model = LinearRegression()
model.fit(X, y)

x_test = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
y_pred = model.predict(x_test)

plt.scatter(X, y, alpha=0.6, label="Data")
plt.plot(x_test, y_pred, color="red", label="Regression")
plt.title("Temperature vs Humidity (Whole Dataset)")
plt.xlabel("Temperature (°C)")
plt.ylabel("Humidity (%)")
plt.legend()
plt.grid(True)
plt.show()

# the first filter
temp_min_1, temp_max_1 = 20.5, 25.5
df1 = df[(df["temperature"] >= temp_min_1) & (df["temperature"] <= temp_max_1)]

X1 = df1["temperature"].to_numpy().reshape(-1, 1)
y1 = df1["humidity"].to_numpy()

model1 = LinearRegression()
model1.fit(X1, y1)

x_test1 = np.linspace(X1.min(), X1.max(), 100).reshape(-1, 1)
y_pred1 = model1.predict(x_test1)

plt.scatter(X1, y1, alpha=0.6, label="Filtered data")
plt.plot(x_test1, y_pred1, color="green", label="Regression (filtered)")
plt.title(f"Temperature vs Humidity (filtered {temp_min_1}–{temp_max_1} °C)")
plt.xlabel("Temperature (°C)")
plt.ylabel("Humidity (%)")
plt.legend()
plt.grid(True)
plt.show()

# even tighter filter
temp_min_2, temp_max_2 = 21.0, 24.8
df2 = df[(df["temperature"] >= temp_min_2) & (df["temperature"] <= temp_max_2)]

X2 = df2["temperature"].to_numpy().reshape(-1, 1)
y2 = df2["humidity"].to_numpy()

model2 = LinearRegression()
model2.fit(X2, y2)

x_test2 = np.linspace(X2.min(), X2.max(), 100).reshape(-1, 1)
y_pred2 = model2.predict(x_test2)

plt.scatter(X2, y2, alpha=0.6, label="Filtered data (2nd)")
plt.plot(x_test2, y_pred2, color="orange", label="Regression (2nd)")
plt.title(f"Temperature vs Humidity (Filtered {temp_min_2}–{temp_max_2} °C)")
plt.xlabel("Temperature (°C)")
plt.ylabel("Humidity (%)")
plt.legend()
plt.grid(True)
plt.show()
