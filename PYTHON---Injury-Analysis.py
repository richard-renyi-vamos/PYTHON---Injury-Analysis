import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- 1. Data Simulation ---
# In a real-world scenario, you would load your data here, e.g., from a CSV file:
# df = pd.read_csv('your_injury_data.csv')

# For this example, we'll create a sample DataFrame.
data = {
    'age': np.random.randint(15, 65, size=200),
    'gender': np.random.choice(['Male', 'Female'], size=200, p=[0.6, 0.4]),
    'body_part': np.random.choice(
        ['Knee', 'Ankle', 'Shoulder', 'Back', 'Wrist', 'Head', 'Hand'],
        size=200,
        p=[0.25, 0.20, 0.15, 0.15, 0.10, 0.10, 0.05]
    ),
    'injury_type': np.random.choice(
        ['Sprain', 'Fracture', 'Strain', 'Concussion', 'Dislocation'],
        size=200,
        p=[0.4, 0.2, 0.2, 0.1, 0.1]
    ),
    'activity': np.random.choice(
        ['Running', 'Soccer', 'Basketball', 'Weightlifting', 'Cycling'],
        size=200
    )
}
df = pd.DataFrame(data)

# --- 2. Data Cleaning and Preparation ---
# Check for missing values
print("--- Initial Data Overview ---")
print(df.info())
print("\nMissing values per column:")
print(df.isnull().sum())

# In a real dataset, you might handle missing values like this:
# df.dropna(inplace=True)  # Remove rows with any missing values
# df['age'].fillna(df['age'].median(), inplace=True) # Or fill with median/mean

# --- 3. Exploratory Data Analysis (EDA) ---
print("\n--- Basic Statistics ---")
print(df.describe()) # Summary statistics for numerical columns (age)

# Set a style for the plots
sns.set_style("whitegrid")
plt.figure(figsize=(16, 12))
plt.suptitle('Comprehensive Injury Analysis', fontsize=20, y=1.02)

# Plot 1: Most Common Injury Types
plt.subplot(2, 2, 1) # (rows, columns, plot_number)
ax1 = sns.countplot(y='injury_type', data=df, order=df['injury_type'].value_counts().index, palette='viridis')
ax1.set_title('Most Common Injury Types', fontsize=14)
ax1.set_xlabel('Number of Incidents', fontsize=12)
ax1.set_ylabel('Injury Type', fontsize=12)

# 

# Plot 2: Most Affected Body Parts
plt.subplot(2, 2, 2)
ax2 = sns.countplot(y='body_part', data=df, order=df['body_part'].value_counts().index, palette='plasma')
ax2.set_title('Most Affected Body Parts', fontsize=14)
ax2.set_xlabel('Number of Incidents', fontsize=12)
ax2.set_ylabel('Body Part', fontsize=12)

# Plot 3: Age Distribution of Injuries
plt.subplot(2, 2, 3)
ax3 = sns.histplot(df['age'], bins=20, kde=True, color='teal')
ax3.set_title('Age Distribution of Injured Individuals', fontsize=14)
ax3.set_xlabel('Age', fontsize=12)
ax3.set_ylabel('Frequency', fontsize=12)

# Plot 4: Injuries by Gender
plt.subplot(2, 2, 4)
ax4 = sns.countplot(x='gender', data=df, palette='magma')
ax4.set_title('Injury Count by Gender', fontsize=14)
ax4.set_xlabel('Gender', fontsize=12)
ax4.set_ylabel('Number of Incidents', fontsize=12)

# Adjust layout and display the plots
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()


# --- 4. Deeper Analysis: Injury Type by Activity ---
plt.figure(figsize=(12, 8))
crosstab_activity_injury = pd.crosstab(df['activity'], df['injury_type'])
sns.heatmap(crosstab_activity_injury, annot=True, fmt='d', cmap='YlGnBu')
plt.title('Heatmap of Injury Type by Activity', fontsize=16)
plt.xlabel('Injury Type', fontsize=12)
plt.ylabel('Activity', fontsize=12)
plt.show()
# 

print("\n--- Crosstabulation: Injury Type vs. Activity ---")
print(crosstab_activity_injury)

