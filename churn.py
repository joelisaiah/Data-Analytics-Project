# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 09:04:43 2026

@author: chris
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

#I'm going to print first 10 digits
print(data.head(10))

#Normal info of the data
print(data.info())



data = data[['tenure','MonthlyCharges','TotalCharges','Churn']]
print(data.head(10))

#cleaning dropping and filling
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
data['TotalCharges'] = data['TotalCharges'].fillna(data['TotalCharges'].mean())
print(data['TotalCharges'].head(10))

# Remove rows where Churn is missing
data = data.dropna(subset=['Churn'])

#Map the churn column 
data['Churn'] = data['Churn'].map({'Yes':1, 'No':0})
print(data['Churn'].head())

#visualising
plt.figure(figsize=(6,4))

sns.countplot(
    x='Churn',
    data=data,
    palette=['#2ecc71', '#e74c3c']  
)

plt.title("Customer Churn Distribution", fontsize=14, fontweight='bold')
plt.xlabel("Churn Status", fontsize=12)
plt.ylabel("Number of Customers", fontsize=12)

plt.xticks([0,1], ['No (Stayed)', 'Yes (Churned)'])

plt.show()

#Train and Test

X = data[['tenure','MonthlyCharges','TotalCharges']]
y = data['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

#Confusion Matrix
cm = confusion_matrix(y_test, predictions)

sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

