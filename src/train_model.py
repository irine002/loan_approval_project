import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle
from preprocess import load_and_preprocess

def train_model():
    # Load cleaned data
    df = load_and_preprocess("data/loan_data.csv")

    # Features and target
    X = df.drop("Loan_Status", axis=1)
    y = df["Loan_Status"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    # Save model
    with open("loan_model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("Model saved as loan_model.pkl")

if __name__ == "__main__":
    train_model()
