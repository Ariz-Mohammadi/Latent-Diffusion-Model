



import torch
import matplotlib.pyplot as plt

# Load the latent tensor
latent = torch.load("latent_10.pt", map_location='cpu')

# Check if it's a dict
if isinstance(latent, dict):
    print("Keys found in file:", latent.keys())
    # You might need to adjust this key
    latent = latent[list(latent.keys())[0]]

# Print shape and type
print("Latent shape:", latent.shape)
print("Latent dtype:", latent.dtype)

# If it's 4D (B, C, H, W), pick first sample
if latent.ndim == 4:
    latent = latent[0]

# Now it should be (C, H, W)
if latent.ndim == 3:
    C, H, W = latent.shape
    print(f"Visualizing {C} channels of size {H}x{W}")

    for i in range(C):
        plt.imshow(latent[i], cmap='viridis')
        plt.title(f"Channel {i}")
        plt.colorbar()
        plt.show()

else:
    print("Unexpected tensor shape. Please check dimensionality.")

import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine

# Assuming `latent` is already loaded
latent = latent.squeeze(0)  # shape: (3, 32, 32)

# 1. Basic Stats
print("=== Channel Statistics ===")
for i in range(latent.shape[0]):
    ch = latent[i].numpy()
    print(f"Channel {i}: mean={ch.mean():.4f}, std={ch.std():.4f}, min={ch.min():.4f}, max={ch.max():.4f}")

# 2. Histogram of values per channel
plt.figure(figsize=(10, 4))
for i in range(latent.shape[0]):
    ch = latent[i].flatten().numpy()
    plt.hist(ch, bins=40, alpha=0.6, label=f"Channel {i}")

plt.title("Value Distribution per Channel")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 3. Cosine Similarity between channels
print("\n=== Cosine Similarity Between Channels ===")
for i in range(latent.shape[0]):
    for j in range(i + 1, latent.shape[0]):
        a = latent[i].flatten().numpy()
        b = latent[j].flatten().numpy()
        sim = 1 - cosine(a, b)
        print(f"Channel {i} vs {j}: cosine similarity = {sim:.4f}")
