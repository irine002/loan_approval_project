🏦 Loan Approval Prediction System

A Machine Learning + Streamlit Web App Project

This project predicts whether a loan application will be approved using Machine Learning.
It uses cleaned data, a Logistic Regression model, and an interactive Streamlit app where users can enter loan applicant details and get instant predictions.

🚀 Features

✔ Predict loan approval based on user inputs
✔ Clean preprocessing pipeline
✔ Trained ML model (Logistic Regression)
✔ Interactive Streamlit web app
✔ Professional project structure
✔ Easy to run locally

📁 Project Structure
loan_approval_project/
│
├── app_streamlit.py           # Streamlit Web App
│
├── src/
│   ├── preprocess.py          # Data loading & preprocessing
│   └── train_model.py         # Model training script
│
├── data/
│   └── .gitkeep               # Placeholder (dataset not included)
│
├── loan_model.pkl             # Saved ML model (ignored in GitHub)
├── requirements.txt           # List of dependencies
└── README.md                  # Project documentation

📥 Dataset (Required)

This project uses the Loan Prediction Dataset from Kaggle:

🔗 https://www.kaggle.com/datasets/ninzaami/loan-predication

After downloading:

Place the dataset here:

loan_approval_project/data/loan_data.csv


⚠️ Dataset is not included in GitHub due to Kaggle licensing.
Follow the link above to download it manually.

🧹 Data Preprocessing

We clean and transform the dataset by:

Handling missing values

Encoding categorical variables

Dropping unnecessary columns

Preparing final features for ML

Run:

python src/preprocess.py

🤖 Model Training

We use Logistic Regression to train the loan approval classifier.

Train the model using:

python src/train_model.py


This will output accuracy and save:

loan_model.pkl

🌐 Streamlit Web App

Run the web app:

streamlit run app_streamlit.py


The app allows users to enter:

Gender

Marital status

Education

Income

Loan details

Credit history

Property area

Then it predicts:

Approved ✅

or

Rejected ❌
🧪 Example Applicant (Approved)

Use these values in the app to test an approved case:

Field	Value
Gender	Male
Married	Yes
Dependents	0
Education	Graduate
Self Employed	No
Applicant Income	5000
Coapplicant Income	2000
Loan Amount	120
Loan Term	360
Credit History	1.0
Property Area	Urban
🚀 Future Improvements

Add Random Forest & compare models

Add visualizations in the app

Add feature importance graphs

Deploy app online (Streamlit Cloud)

👤 Author

Irine Vincent
Data Science & Machine Learning Enthusiast
