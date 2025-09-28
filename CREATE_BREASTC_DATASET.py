import pandas as pd
from sklearn.preprocessing import MinMaxScaler

print("🚀 Starting Breast Cancer Wisconsin data processing...")

# --- 1. Load Breast Cancer Data ---
# The data is loaded from the public UCI repository.
# Column names are added as they are not in the source file.
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/breast-cancer-wisconsin.data"
column_names = [
    'id', 'clump_thickness', 'uniformity_cell_size', 'uniformity_cell_shape',
    'marginal_adhesion', 'single_epithelial_size', 'bare_nuclei',
    'bland_chromatin', 'normal_nucleoli', 'mitoses', 'class'
]
df = pd.read_csv(url, names=column_names)
print("✅ Breast Cancer data loaded successfully.")

# --- 2. Handle Missing Values ---
# The dataset uses '?' for missing values. We replace them with NaN and drop those rows.
df.replace('?', pd.NA, inplace=True)
df.dropna(inplace=True)
print("✅ Missing values handled.")

# --- 3. Feature Selection ---
# Keep only the two features specified in the paper [cite: 152]
df_selected = df[['clump_thickness', 'uniformity_cell_size']].astype(float)

# --- 4. Label Encoding ---
# Map class labels to binary: 2 (benign) -> 0, 4 (malignant) -> 1 [cite: 155, 156]
binary_targets = df['class'].apply(lambda x: 0 if x == 2 else 1)
print("✅ Features selected and labels encoded to binary.")

# --- 5. Scale Features ---
# Scale the selected features to the [0, 1] range [cite: 152]
scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(df_selected)

# Create the final DataFrame
df_final = pd.DataFrame(data=features_scaled, columns=['clump_thickness_scaled', 'uniformity_cell_size_scaled'])
df_final['targets'] = binary_targets
print("✅ Features scaled successfully.")

# --- 6. Save to a CSV File ---
output_filename = 'breast_cancer1_dataset.csv'
df_final.to_csv(output_filename, index=False)

print(f"\n🎉 Success! Processed data saved to '{output_filename}'.")
print("\nDataFrame Head:")
print(df_final.head())