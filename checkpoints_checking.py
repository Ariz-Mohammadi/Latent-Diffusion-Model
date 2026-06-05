import torch

# Specify the paths to the checkpoints
ckpt1_path = "/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training/vqvae_autoencoder_ckpt.pth"
ckpt2_path = "/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training/vqvae_old.pth"

# Load the checkpoints onto the same device (e.g., CPU)
device = 'cpu'
ckpt1 = torch.load(ckpt1_path, map_location=device)
ckpt2 = torch.load(ckpt2_path, map_location=device)

# Initialize flags
are_identical = True

print("Comparing Checkpoints...")

# Compare keys and values in the checkpoints
for key in ckpt1.keys():
    if key not in ckpt2:
        print(f"Key {key} is missing in the second checkpoint.")
        are_identical = False
    elif not torch.equal(ckpt1[key], ckpt2[key]):
        print(f"Mismatch in key: {key}")
        print(f"Value in Checkpoint 1: {ckpt1[key]}")
        print(f"Value in Checkpoint 2: {ckpt2[key]}")
        are_identical = False

# Check for keys in Checkpoint 2 that are missing in Checkpoint 1
for key in ckpt2.keys():
    if key not in ckpt1:
        print(f"Key {key} is missing in the first checkpoint.")
        are_identical = False

# Print the overall result
if are_identical:
    print("The checkpoints are identical.")
else:
    print("The checkpoints are different.")

# Check metadata (e.g., training epoch)
print("\nMetadata:")
print("Epoch in Checkpoint 1:", ckpt1.get('epoch', 'Not found'))
print("Epoch in Checkpoint 2:", ckpt2.get('epoch', 'Not found'))

# Print all keys for further debugging
print("\nKeys in Checkpoint 1:")
print(list(ckpt1.keys()))
print("\nKeys in Checkpoint 2:")
print(list(ckpt2.keys()))
