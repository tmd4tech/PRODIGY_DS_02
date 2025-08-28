import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the Titanic test dataset
df = pd.read_csv("test.csv")

# --- Data Cleaning ---
# Check for missing values
print("Missing values per column:\n", df.isnull().sum())

# Fill missing 'Age' with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing 'Fare' with median (if any)
df['Fare'].fillna(df['Fare'].median(), inplace=True)

# Fill missing 'Embarked' with mode (most common value)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# For 'Cabin', create a new feature: HasCabin (1 if cabin info present, 0 if missing)
df['HasCabin'] = df['Cabin'].notnull().astype(int)

# --- Exploratory Data Analysis (EDA) ---

# 1. Distribution of Age
plt.figure(figsize=(8,4))
sns.histplot(df['Age'], bins=20, kde=True)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# 2. Passenger Class distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', data=df)
plt.title('Passenger Class Distribution')
plt.xlabel('Pclass')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# 3. Sex distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', data=df)
plt.title('Sex Distribution')
plt.xlabel('Sex')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# 4. Fare distribution by class
plt.figure(figsize=(8,4))
sns.boxplot(x='Pclass', y='Fare', data=df)
plt.title('Fare Distribution by Passenger Class')
plt.xlabel('Pclass')
plt.ylabel('Fare')
plt.tight_layout()
plt.show()

# 5. Age distribution by Sex and Pclass
plt.figure(figsize=(10,6))
sns.violinplot(x='Pclass', y='Age', hue='Sex', data=df, split=True)
plt.title('Age Distribution by Sex and Passenger Class')
plt.xlabel('Pclass')
plt.ylabel('Age')
plt.tight_layout()
plt.show()

# 6. Embarked distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Embarked', data=df)
plt.title('Port of Embarkation Distribution')
plt.xlabel('Embarked')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# --- Relationships and Patterns ---
# Example: Relationship between Age and Fare
plt.figure(figsize=(8,6))
sns.scatterplot(x='Age', y='Fare', hue='Pclass', data=df)
plt.title('Age vs Fare by Passenger Class')
plt.xlabel('Age')
plt.ylabel('Fare')
plt.tight_layout()
plt.show()

# Example: HasCabin vs Pclass
plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='HasCabin', data=df)
plt.title('Cabin Info Availability by Passenger Class')
plt.xlabel('Pclass')
plt.ylabel('Count')
plt.legend(title='Has Cabin')
plt.tight_layout()
plt.show()