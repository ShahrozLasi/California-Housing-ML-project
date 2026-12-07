import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing(as_frame=True)
df= housing.frame

# print(df.head())
# print(df.shape)

# Statistical summary of the dataset
# print(df.describe())

# Missing values
print(df.isnull().sum())

# Duplicate values
print(df.duplicated().sum())

# Visualize the distribution of the target variable
df.hist(figsize=(12, 10), bins=30)
plt.tight_layout()
plt.show()

# Correlation matrix
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.show()

