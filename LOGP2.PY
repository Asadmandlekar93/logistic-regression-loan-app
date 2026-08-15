import pandas as pd
from sklearn.linear_model import LogisticRegression

# Dataset
data = {
    "Salary": [20000, 30000, 40000, 50000, 60000, 70000],
    "Loan": [0, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df[["Salary"]]
y = df["Loan"]

# Create model
model = LogisticRegression()

# Train model
model.fit(X, y)

# Predict for a person earning ₹55,000
prediction = model.predict([[55000]])

print("Prediction:", prediction)

if prediction[0] == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")