# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 09:23:46 2026

@author: SPARSHA
"""
#step1:import libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

#step 2:load dataset
df=pd.read_csv("E:\\4JN22IS149\\housing_prices.csv")
 #step 3: basic data inspection
df.head()
df.tail()
df.shape
df.columns
df.info()
#step 4: statsitical summary
df.describe()
#stwp 5: check mussing values
df.isnull().sum()

#stwp 6: univariate analysis
plt.figure()
plt.hist(df['Price_Lakhs'],bins=30)
plt.title("price distibution")
plt.xlabel("price")
plt.ylabel("frequency")
plt.show()

#step 7: bivariate analysis
plt.figure()
plt.scatter(df["Area_sqft"],
df['Price_Lakhs'])
plt.xlabel("Area_sqft")
plt.ylabel("price")
plt.title("area vs price")
plt.show()

#step 8: bar plot
df.groupby("Location")['Price_Lakhs'].mean().plot(kind='bar')
plt.title("average price by location")
plt.xlabel("location")
plt.ylabel("avg price")
plt.show()
corr=df.corr(numeric_only=True)
plt.figure(figsize=(6,4))
sns.heatmap(corr,annot=True)
plt.title("Corelation heatmap")
plt.show()

#step 9: bedroom vs price
df.groupby("Bedrooms")['Price_Lakhs'].mean().plot(kind='bar')
plt.title("average price by no of bedrooms")
plt.xlabel("bedroom")
plt.ylabel("avg price")
plt.show()
#step 10 : area vs price
df.groupby("Area_sqft")['Price_Lakhs'].mean().plot(kind='bar')
plt.title("average price by area")
plt.xlabel("area")
plt.ylabel("avg price")
plt.show()
#step 11: save dataset for modeling
df.to_csv("housing_eda_ready.csv",index=False)
