import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_and_preprocess(path="data/loan_data.csv"):
    df = pd.read_csv(path)


    # Drop Loan_ID (not useful)
    if "Loan_ID" in df.columns:
        df = df.drop("Loan_ID", axis=1)

    # Fill missing values
    df["Gender"].fillna(df["Gender"].mode()[0], inplace=True)
    df["Married"].fillna(df["Married"].mode()[0], inplace=True)
    df["Dependents"].fillna(df["Dependents"].mode()[0], inplace=True)
    df["Self_Employed"].fillna(df["Self_Employed"].mode()[0], inplace=True)
    df["LoanAmount"].fillna(df["LoanAmount"].median(), inplace=True)
    df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].median(), inplace=True)
    df["Credit_History"].fillna(df["Credit_History"].mode()[0], inplace=True)

    # Convert categorical to numerical
    label_cols = ["Gender", "Married", "Education", "Self_Employed",
                  "Property_Area", "Loan_Status", "Dependents"]

    le = LabelEncoder()
    for col in label_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    return df


if __name__ == "__main__":
    clean_df = load_and_preprocess()
    print(clean_df.head())
    print("\nCleaned dataset shape:", clean_df.shape)
