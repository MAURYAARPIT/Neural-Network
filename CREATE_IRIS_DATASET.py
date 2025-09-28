import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler

print("🚀 Starting Iris data processing...")

# --- 1. Load Iris Data ---
iris = load_iris()
# Create a DataFrame for easier manipulation
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target
print("✅ Iris data loaded successfully.")

# --- 2. Feature Selection ---
# Keep only the two features specified in the paper [cite: 158]
df_selected = df[['petal length (cm)', 'petal width (cm)']]

# --- 3. Label Encoding ---
# Map targets to binary classes: setosa -> 0, others -> 1 [cite: 161, 162, 163]
# Original labels: 0=setosa, 1=versicolor, 2=virginica
binary_targets = df['target'].apply(lambda x: 0 if x == 0 else 1)
print("✅ Features selected and labels encoded to binary.")

# --- 4. Scale Features ---
# Scale the selected features to the [0, 1] range [cite: 158]
scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(df_selected)

# Create the final DataFrame
df_final = pd.DataFrame(data=features_scaled, columns=['petal_length_scaled', 'petal_width_scaled'])
df_final['targets'] = binary_targets
print("✅ Features scaled successfully.")

# --- 5. Save to a CSV File ---
output_filename = 'iris_dataset1.csv'
df_final.to_csv(output_filename, index=False)

print(f"\n🎉 Success! Processed data saved to '{output_filename}'.")
print("\nDataFrame Head:")
print(df_final.head())