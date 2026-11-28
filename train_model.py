import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create ML pipeline
model = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=5000, random_state=42))
])

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print('Model Training Completed Successfully!')
print('Dataset Shape:', X.shape)
print('Training Samples:', len(X_train))
print('Testing Samples:', len(X_test))
print('Model Accuracy:', round(accuracy * 100, 2), '%')
print('\nClassification Report:')
print(classification_report(y_test, predictions, target_names=data.target_names))

# Save model
joblib.dump(model, 'model.joblib')
print('\nModel saved as model.joblib')
