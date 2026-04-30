📌 Healthcare Predictive Analytics – Diabetes Detection


🎯 Goal

Predict whether a patient is likely to have diabetes using machine learning.

📊 Dataset

Diabetes Dataset(Kaggle)
Public dataset (no personal data)

How to Run the Project...


🔹 1. Clone Repository
git clone https://github.com/naveengopan2007-cpu/healthcare-predictive-analysis.git
cd healthcare-predictive-analytics
🔹 2. Install Dependencies
pip install -r requirements.txt
🔹 3. Run Machine Learning Script
cd src
python run_model.py
🔹 4. Run Web Application
cd ..
python -m streamlit run app.py


⚙️ Tech Stack

Python
Pandas
Scikit-learn
Matplotlib / Seaborn


🚀 Features


Data preprocessing
Feature scaling
Machine learning model
Feature importance visualization

📁 Project Structure
healthcare-predictive-analytics/
│
├── app.py
├── data/
│   └── diabetes.csv
├── notebook/
│   └── analysis.ipynb
├── src/
│   ├── run_model.py
│   ├── model.py
│   ├── model.pkl
│   ├── scaler.pkl
│
├── README.md
├── requirements.txt


💻 Application Preview

The Streamlit app allows users to:

Enter medical parameters
Get real-time diabetes prediction
View results instantly


📈 Results


Accuracy: ~75–85% (depending on model)

⚠️ Ethics


No real patient data used
Not a replacement for medical advice
Ensures privacy and fairness
