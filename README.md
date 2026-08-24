Employee Data Preprocessing
     This project was completed as part of my AI Pioneers – Machine Learning Internship at YuvaIntern. The project focuses on preparing an employee dataset for machine learning by performing data cleaning, preprocessing, and exploratory data analysis using Python.

Objective
     The main objective is to understand and implement the basic data preprocessing techniques required before applying machine learning algorithms.

Technologies Used
 -Python
 -Pandas
 -NumPy
 -Matplotlib
 -Scikit-learn
 -MinMaxScaler
 -Dataset

The project uses a sample employee dataset containing information such as:
 -Age
 -Gender
 -Department
 -Education
 -Experience
 -Monthly Salary
 -Performance Score
 -Overtime
 -Promotion Status

The dataset contains missing values and categorical variables so that different preprocessing techniques can be demonstrated.

Preprocessing Steps:
    The following steps were performed:
    -Loaded the dataset using Pandas.
    -Inspected the dataset using head(), shape(), info(), and describe().
    -Identified missing values using isnull().sum().
    -Handled missing numerical values using the median.
    -Handled the missing categorical value using the mode.
    -Selected relevant features.
    -Converted categorical variables into numerical values using one-hot encoding.
    -Normalized numerical features using MinMaxScaler.
    -Performed Exploratory Data Analysis (EDA).
    -Saved the final preprocessed dataset.
    -EDA

The project includes visualizations for:
  -Average monthly salary by department
  -Performance score distribution
  -Experience vs. monthly salary
  -Employee promotion status
  -Project Files
  -Employee-Data-Preprocessing/
      │
      ├── employee_data.csv
      ├── employee_data_preprocessed.csv
      ├── employee_data_preprocessing.py
      ├── YuvaIntern_Week1_ML_Data_Preprocessing_Report2.docx
      └── README.md

Result
  The raw employee dataset was successfully cleaned and transformed into a machine-learning-ready dataset. Missing values were handled, categorical variables were encoded, numerical features were normalized, and EDA was performed to understand the data.
