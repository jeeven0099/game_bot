import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load CSV
df = pd.read_csv("audio_features_hms.csv")

# Separate goal rows (first 21 rows)
goal_rows = df.iloc[:21]

# Numeric columns
numeric_cols = ['rms', 'spectral_centroid', 'spectral_bandwidth', 'spectral_flatness', 'zero_crossing_rate', 'tempo']

# Correlation matrices
goal_corr = goal_rows[numeric_cols].corr()
all_corr = df[numeric_cols].corr()

# Heatmaps
plt.figure(figsize=(16,6))

plt.subplot(1,2,1)
sns.heatmap(goal_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title("Correlation During Goals")

plt.subplot(1,2,2)
sns.heatmap(all_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title("Correlation for Entire Game")

plt.show()

# Mean values
goal_means = goal_rows[numeric_cols].mean()
all_means = df[numeric_cols].mean()

# Bar plot for mean comparison
mean_df = pd.DataFrame({'During Goals': goal_means, 'Entire Game': all_means})
mean_df.plot(kind='bar', figsize=(10,6))
plt.title("Mean Audio Feature Values: Goals vs Entire Game")
plt.ylabel("Feature Value")
plt.xticks(rotation=45)
plt.show()
