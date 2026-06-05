# tools/sample_ddpm_clmk.py
# ===============================================================
# Generate a single image from your class-+-mask-conditioned DDPM
# ===============================================================
print('Hi')
# tools/sample_ddpm_clmk.py
# ===============================================================
# Generate a single image from your class-+-mask-conditioned DDPM
# ===============================================================

# tools/sample_ddpm_clmk.py
# ===============================================================
# Generate a single image from your class+mask–conditioned DDPM
# ===============================================================

import os
import argparse
import yaml
import torch
import gc
from PIL import Image
import torchvision.transforms as T
import torchvision

from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from models.unet_cond_base import Unet
from models.vqvae import VQVAE




def load_state(model, ckpt_path, device):
    """
    Load checkpoint weights into model (kept in FP32).
    """
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def enable_memory_savings(unet):
    """
    If the U-Net has attention-slicing or gradient-checkpointing hooks, enable them.
    """
    try:
        unet.enable_attention_slicing()
        print("→ Enabled attention slicing in U-Net.")
    except:
        pass
    try:
        unet.enable_gradient_checkpointing()
        print("→ Enabled gradient checkpointing in U-Net.")
    except:
        pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="High-Quality Conditional DDPM Sampling (256→32 latent) with AMP"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to your YAML config (e.g. config/Breast_clmk_VinDr.yaml)"
    )
    parser.add_argument(
        "--unet_ckpt", type=str, required=True,
        help="Path to the trained U-Net checkpoint (.pth)"
    )
    parser.add_argument(
        "--vqvae_ckpt", type=str, required=True,
        help="Path to the trained VQ-VAE autoencoder checkpoint (.pth)"
    )
    parser.add_argument(
        "--mask", type=str, required=True,
        help="Path to a single-channel mammography mask (PNG/JPG)"
    )
    parser.add_argument(
        "--class_id", type=int, required=True,
        help="Integer class ID (0…num_classes−1) for one-hot conditioning"
    )
    parser.add_argument(
        "--out", type=str, required=True,
        help="Output image path (PNG)"
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="Device to run on, e.g. cuda:0 or cpu"
    )
    parser.add_argument(
        "--guidance", type=float, default=8.0,
        help="Classifier-Free Guidance scale (7.5–9.0 recommended)"
    )
    parser.add_argument(
        "--fp16", action="store_true",
        help="Wrap U-Net calls in AMP autocast for mixed precision"
    )
    return parser.parse_args()


def main(args):
    # 1) Device setup
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    use_cuda = (device.type == "cuda")
    torch.cuda.empty_cache()
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

    # 2) Load YAML config
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    dataset_cfg   = cfg["dataset_config"]
    diffusion_cfg = cfg["diffusion_params"]
    ldm_cfg       = cfg["ldm_params"]
    ae_cfg        = cfg["autoencoder_params"]
    t_cfg         = cfg["train_params"]

    # 3) Build the linear noise scheduler (full 1000 steps)
    num_timesteps = diffusion_cfg["num_timesteps"]
    scheduler = LinearNoiseScheduler(
        num_timesteps = num_timesteps,
        beta_start    = diffusion_cfg["beta_start"],
        beta_end      = diffusion_cfg["beta_end"]
    )

    # 4) Instantiate conditional U-Net (weights remain FP32)
    unet_ckpt = t_cfg.get("ldm_best_pth", t_cfg["ldm_ckpt_name"])
    unet = Unet(
        im_channels  = ae_cfg["z_channels"],   # e.g. 3 latent channels
        model_config = ldm_cfg                # pass full LDM params dict
    ).to(device)
    unet = load_state(unet, unet_ckpt, device)  # loaded as FP32
    if use_cuda:
        enable_memory_savings(unet)

    # 5) Load VQ-VAE autoencoder on CPU (decode only)
    vqvae = VQVAE(
        im_channels  = dataset_cfg["im_channels"],
        model_config = ae_cfg
    )
    vq_ckpt = t_cfg["vqvae_autoencoder_ckpt_name"]
    vqvae = load_state(vqvae, vq_ckpt, torch.device("cpu"))  # FP32

    # 6) Compute latent spatial size: 256→32
    im_size     = dataset_cfg["im_size"]  # e.g. 256
    down_factor = 1
    for d in ae_cfg["down_sample"]:
        if d:
            down_factor *= 2
    H_lat = W_lat = im_size // down_factor  # 256 // 8 = 32

    # 7) Prepare conditioning (all in FP32)
    num_classes  = ldm_cfg["condition_config"]["class_condition_config"]["num_classes"]
    class_onehot = torch.zeros(1, num_classes, device=device, dtype=torch.float32)
    class_onehot[0, args.class_id] = 1.0

    mask_img = Image.open(args.mask).convert("L").resize((H_lat, W_lat))
    mask_tensor = T.ToTensor()(mask_img).unsqueeze(0).to(device, dtype=torch.float32)  # [1,1,32,32]
    mask_tensor = mask_tensor * 2.0 - 1.0  # scale [0,1]→[-1,1]

    zero_class = torch.zeros_like(class_onehot)
    zero_mask  = torch.zeros_like(mask_tensor)

    # 8) Sampling: z ~ N(0,I) (start in FP32)
    latent_channels = ae_cfg["z_channels"]  # e.g. 3
    with torch.no_grad():
        z = torch.randn(1, latent_channels, H_lat, W_lat, device=device, dtype=torch.float32)

        x0_pred = None
        for t in reversed(range(num_timesteps)):
            t_tensor = torch.tensor([t], device=device)

            # 8a) Conditional forward under autocast if requested
            if use_cuda and args.fp16:
                with autocast():
                    eps_c = unet(
                        z,
                        t_tensor,
                        cond_input={"class": class_onehot, "image": mask_tensor}
                    )
            else:
                eps_c = unet(
                    z,
                    t_tensor,
                    cond_input={"class": class_onehot, "image": mask_tensor}
                )

            del t_tensor
            if use_cuda:
                torch.cuda.empty_cache()
                gc.collect()

            # 8b) Unconditional forward
            t_val = torch.tensor([t], device=device)
            if use_cuda and args.fp16:
                with autocast():
                    eps_u = unet(
                        z,
                        t_val,
                        cond_input={"class": zero_class, "image": zero_mask}
                    )
            else:
                eps_u = unet(
                    z,
                    t_val,
                    cond_input={"class": zero_class, "image": zero_mask}
                )

            # 8c) Classifier-Free Guidance (in FP32 or FP16 context)
            eps = eps_u + args.guidance * (eps_c - eps_u)

            # 8d) One reverse-diffusion step (scheduler expects FP32)
            z, x0_pred = scheduler.sample_prev_timestep(z, eps.float(), t)

            # 8e) Cleanup
            del eps_c, eps_u, eps
            if use_cuda and (t % 10 == 0):
                torch.cuda.empty_cache()
                gc.collect()

        # 9) Decode final x0_pred via VQ-VAE
        # x0_pred is FP32; move VQ-VAE to GPU only now
        if use_cuda:
            vqvae = vqvae.to(device)
            recon = vqvae.decode(x0_pred.float())
        else:
            x0_cpu = x0_pred.cpu().float()
            recon = vqvae.decode(x0_cpu)

        # Scale from [-1,1]→[0,1] and save
        recon = (recon.clamp(-1,1) + 1.0) / 2.0
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torchvision.utils.save_image(recon, args.out)

    print(f"Saved high-quality 256×256 sample to {args.out}")


if __name__ == "__main__":
    args = parse_args()
    main(args)



#python -m tools.sample_ddpm_clmk \
#  --config     config/Breast_clmk_VinDr.yaml \
#  --unet_ckpt  /cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_VinDr/ldm_best.pth \
#  --vqvae_ckpt /cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_VinDr/vqvae_ckpt_epoch_190.pth \
#  --mask       /cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast/4masks/mask_cls_4.jpg \
#  --class_id   2 \
#  --out        samples/high_quality_vindr_256.png \
#  --device     cuda:1 \
#  --guidance   5.0 \
#  --fp16#if u dont have memmory deficiency remove this part
