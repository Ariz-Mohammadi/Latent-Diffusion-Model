import torch
import yaml
import os
from torchvision.utils import save_image
from models.vqvae_4channel import VQVAE
from PIL import Image
import torchvision.transforms as transforms

device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

def test_vqvae(config_path, vqvae_checkpoint, img_path=None, mask_path=None, latent_path=None, class_id=0, save_path="vqvae_test"):
    try:
        print(f"\nTesting class_id: {class_id}")
        print("Loading config")
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        autoencoder_config = config['autoencoder_params']
        print("Initializing VQ-VAE")
        vqvae_model = VQVAE(
            im_channels=autoencoder_config.get('im_channels', 2),
            num_classes=4,
            model_config=autoencoder_config
        ).to(device)
        vqvae_model.load_state_dict(torch.load(vqvae_checkpoint, map_location=device, weights_only=True))
        vqvae_model.eval()
        print("VQ-VAE loaded")

        # Transforms
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])
        mask_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])

        # Input
        if img_path and mask_path:
            if not (os.path.exists(img_path) and os.path.exists(mask_path)):
                raise FileNotFoundError(f"Image {img_path} or mask {mask_path} not found")
            image = Image.open(img_path)
            mask = Image.open(mask_path).convert('L')
            image = transform(image).unsqueeze(0).to(device)  # [1, 1, 256, 256]
            mask = mask_transform(mask).unsqueeze(0).to(device)  # [1, 1, 256, 256]
            joint_input = torch.cat([image, mask], dim=1)  # [1, 2, 256, 256]
            print(f"Loaded image+mask shape: {joint_input.shape}")
        elif latent_path:
            if not os.path.exists(latent_path):
                raise FileNotFoundError(f"Latent file not found: {latent_path}")
            z = torch.load(latent_path, map_location=device, weights_only=True)
            if z.dim() == 3:
                z = z.unsqueeze(0)
            print(f"Loaded latent shape: {z.shape}")
        else:
            raise ValueError("Must provide img_path+mask_path or latent_path")

        os.makedirs(save_path, exist_ok=True)

        with torch.no_grad():
            if img_path and mask_path:
        # Full forward pass to get properly reconstructed output
                recon, z, quantize_losses = vqvae_model(joint_input, torch.tensor([class_id]).to(device))

        # Save input
                save_image(image, os.path.join(save_path, "input_image.png"))
                save_image(mask, os.path.join(save_path, "input_mask.png"))

                print(f"Encoded z shape: {z.shape}, min: {z.min().item()}, max: {z.max().item()}")
                print(f"Quantize losses: codebook={quantize_losses['codebook_loss'].item()}, commitment={quantize_losses['commitment_loss'].item()}")
            else:
        # For latent reconstruction, you'd still need the skip connections for best results
        # Without them, quality will be reduced
                recon = vqvae_model.decode(z, skip_connections=None, class_ids=torch.tensor([class_id]).to(device))

            print(f"Reconstructed shape: {recon.shape}, min: {recon.min().item()}, max: {recon.max().item()}")

    except Exception as e:
        print(f"Error in test_vqvae: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    config_path = "config/Breast_clscon_4channel.yaml"
    vqvae_checkpoint = "/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_4class_joint/vqvae_final_ckpt.pth"
    img_path = "/cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast/RIGHT-CC/Calc-Test_P_00077_RIGHT_CC.jpg"
    mask_path = "/cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast/mask/Calc-Test_P_00077_RIGHT_CC.jpg"
    latent_path = None

    test_vqvae(config_path, vqvae_checkpoint, img_path, mask_path, latent_path, class_id=0, save_path="vqvae_test_class_0")