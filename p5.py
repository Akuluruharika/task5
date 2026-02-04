import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
data = pd.read_csv("rating_final.csv")

# Features & target
X = data.drop("rating", axis=1)
y = data["rating"]

# Encode categorical columns separately
encoders = {}
for col in X.columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Test
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
print("\nEnter restaurant details:")

sample = []
for col in X.columns:
    val = input(f"{col}: ")
    sample.append(val)

# Encode new input correctly
sample_encoded = []
for i, col in enumerate(X.columns):
    le = encoders[col]
    sample_encoded.append(le.transform([sample[i]])[0])
sample_df = pd.DataFrame([sample_encoded], columns=X.columns)
prediction = model.predict(sample_df)

print("\nPredicted Rating:", prediction[0])
