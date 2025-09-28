import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.datasets import mnist

print("🚀 Starting MNIST data processing for 2 components...")

# --- 1. Load MNIST Data ---
(x_train, y_train), (x_test, y_test) = mnist.load_data()
print("✅ MNIST data loaded successfully.")

# --- 2. Combine and Filter for Digits 0 and 1 ---
x_full = np.concatenate([x_train, x_test])
y_full = np.concatenate([y_train, y_test])

mask = (y_full == 0) | (y_full == 1)
x_filtered = x_full[mask]
y_filtered = y_full[mask]
print(f"✅ Data filtered for digits 0 and 1. Found {len(y_filtered)} samples.")

# --- 3. Preprocess the Image Data ---
num_samples = x_filtered.shape[0]
x_flattened = x_filtered.reshape(num_samples, -1)

scaler = MinMaxScaler()
x_scaled = scaler.fit_transform(x_flattened)
print("✅ Images flattened and scaled.")

# --- 4. Apply PCA to Reduce to 2 Components ---
# The only change needed is on this line
NUM_COMPONENTS = 2 
pca = PCA(n_components=NUM_COMPONENTS)

x_pca = pca.fit_transform(x_scaled)

explained_variance = sum(pca.explained_variance_ratio_)
print(f"✅ PCA applied. The {NUM_COMPONENTS} components retain {explained_variance * 100:.2f}% of the original variance.")

# --- 5. Save to a CSV File ---
df_pca = pd.DataFrame(
    data=x_pca,
    columns=[f'PCA_{i}' for i in range(NUM_COMPONENTS)]
)
df_pca['targets'] = y_filtered

# Updated the filename to reflect the change
output_filename = 'MNIST_dataset1.csv'

df_pca.to_csv(output_filename, index=False)

print(f"\n🎉 Success! Processed data saved to '{output_filename}'.")
print("\nDataFrame Head:")
print(df_pca.head())