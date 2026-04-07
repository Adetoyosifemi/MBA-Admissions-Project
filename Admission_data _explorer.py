# Import library
import matplotlib.pyplot as plt
import numpy as np 
import pandas as pd
import seaborn as sns
from scipy import stats


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report


# Import data
file_path = "MBA.csv" 
data = pd.read_csv(file_path)

# DATA CLEANING

print(data.head())
# Check number of rows and columns
print("Shape of dataset:", data.shape)

# Check for missing values
print("Total missing values:")
print(data.isnull().sum())
print("\nPercentage of missing values:")
print((data.isnull().sum() / len(data)) * 100)


# Replace missing values in admission and race
data["admission"] = data["admission"].fillna("Not Admitted")
data["race"] = data["race"].fillna("International students")

# Check result
print(data["race"].value_counts())
print(data["admission"].value_counts())

# Check for duplicate Application ID
duplicate_count = data.duplicated(subset=["application_id"]).sum()
print("Number of duplicate application IDs:", duplicate_count)

# DATA EXPLORATION

# compare Categorical variables
# gender and admission status

# Contingency table
gender_table = pd.crosstab(data['gender'], data['admission'])
print(gender_table)

# Proportions
print(gender_table.div(gender_table.sum(axis=1), axis=0))
percent = pd.crosstab(
    data["gender"],
    data["admission"],
    normalize="index"
) * 100
print(percent)

# Chi-square test
chi2, p, dof, expected = stats.chi2_contingency(gender_table)
print("Gender Chi-square:", chi2, p)

# Visualization
percent.plot(kind="bar", stacked=True)
plt.title("Admission Status by Gender (%)")
plt.xlabel("Gender")
plt.ylabel("Percentage")
plt.legend(title="Admission Status")
plt.show()

# Application distribution by race
# Count values
race_counts = data["race"].value_counts()

# Plot pie chart
plt.figure()
plt.pie(
    race_counts,
    labels=race_counts.index,
    autopct="%1.1f%%"
)
plt.title("Application Distribution by Race")
plt.show()

# Application distribution by Major
major_counts = data["major"].value_counts()

# Plot pie chart
plt.figure()
plt.pie(
    major_counts,
    labels=major_counts.index,
    autopct="%1.1f%%"
)
plt.title("Application Distribution by Major")
plt.show()

# Application distribution by work Industry
plt.figure(figsize=(8,5))
industry_percent = data["work_industry"].value_counts(normalize=True) * 100

industry_percent.plot(kind="barh")

plt.title("Application Distribution by Work Industry (%)")
plt.xlabel("Percentage (%)")
plt.ylabel("Work Industry")

plt.show()

# Application Distribution for numeric variable

print("\n=== GROUP MEANS BY ADMISSION ===")
group_means = data.groupby('admission')[['gpa', 'gmat', 'work_exp']].mean()
print(group_means)

print("\n=== GROUP MEDIANS BY ADMISSION ===")
group_medians = data.groupby('admission')[['gpa', 'gmat', 'work_exp']].median()
print(group_medians)

# GPA
plt.figure()
sns.boxplot(x='admission', y='gpa', data=data)
plt.title("GPA Distribution by Admission")
plt.show()

# GMAT
plt.figure()
sns.boxplot(x='admission', y='gmat', data=data)
plt.title("GMAT Distribution by Admission")
plt.show()

# Work Experience
plt.figure()
sns.boxplot(x='admission', y='work_exp', data=data)
plt.title("Work Experience by Admission")
plt.show()

# Acceptance Rate
acceptance_rate = (data["admission"] == "Admit").mean() * 100
print("Acceptance Rate:", acceptance_rate, "%")

# Accepted distribution by major
# Filter admitted students
admitted_df = data[data["admission"] == "Admit"]

# Calculate percentages
percent = admitted_df["major"].value_counts(normalize=True) * 100
admitted_df["major"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)
plt.title("Accepted Students by Major")
plt.ylabel("") 
plt.show()

# Distribution of admitted students by gmat score
plt.figure(figsize=(8,5))

sns.histplot(
    data=admitted_df,
    x="gmat",
    bins=10
)
plt.title("Distribution of Accepted Students by GMAT Score")
plt.xlabel("GMAT Score")
plt.ylabel("Number of Accepted Students")
plt.show()

# Distribution of admitted students by work industry
plt.figure(figsize=(8,5))

sns.countplot(
    data=admitted_df,
    y="work_industry",
    order=admitted_df["work_industry"].value_counts().index
)
plt.title("Distribution of Admitted Students by Work Industry")
plt.xlabel("Number of Students")
plt.ylabel("Industry")

plt.show()


# Distribution of admitted students by work experience
plt.figure(figsize=(8,5))

sns.histplot(
    data=admitted_df,
    x="work_exp",
)

plt.title("Distribution of Admitted Students by Work Experience")
plt.xlabel("Years of Work Experience")
plt.ylabel("Number of Students")

plt.show()

# Statistical testing
# Separate groups
admit = data[data['admission'] == 'Admit']
reject = data[data['admission'] != 'Admit']

print("\n=== T-TEST RESULTS ===")

# GPA
t_gpa = stats.ttest_ind(admit['gpa'], reject['gpa'], nan_policy='omit')
print("GPA:", t_gpa)

# GMAT
t_gmat = stats.ttest_ind(admit['gmat'], reject['gmat'], nan_policy='omit')
print("GMAT:", t_gmat)

# Work Experience
t_exp = stats.ttest_ind(admit['work_exp'], reject['work_exp'], nan_policy='omit')
print("Work Experience:", t_exp)

# MODELLING
# Clean column names
data.columns = data.columns.str.lower().str.strip()

# Data cleaning

# Keep relevant columns
data = data[['gpa', 'gmat', 'work_exp', 'gender', 'international', 'admission']]

# Drop missing values
data = data.dropna()

# Convert admission to binary
data['admission'] = data['admission'].apply(lambda x: 1 if str(x).lower() == 'admit' else 0)

# Encode categorical variables
le_gender = LabelEncoder()
data['gender'] = le_gender.fit_transform(data['gender'])

le_int = LabelEncoder()
data['international'] = le_int.fit_transform(data['international'])


# Define features and Targets
X = data[['gpa', 'gmat', 'work_exp', 'gender', 'international']]
y = data['admission']


# TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TRAIN MODEL
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# MODEL PERFORMANCE
y_pred = model.predict(X_test)
print("\n=== MODEL PERFORMANCE ===")
print(classification_report(y_test, y_pred))

# FEATURE IMPORTANCE
# Get coefficients
importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
})

# Absolute importance
importance['Absolute_Importance'] = importance['Coefficient'].abs()

# Sort by importance
importance = importance.sort_values(by='Absolute_Importance', ascending=False)

print("\n=== FEATURE IMPORTANCE ===")
print(importance)

# VISUALIZE IMPORTANCE

plt.figure(figsize=(8, 5))
sns.barplot(data=importance, x='Coefficient', y='Feature')
plt.title("Factors Influencing MBA Admission")
plt.show()

