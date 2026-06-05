import torch
import torchvision
import argparse
import yaml
import os
from torchvision.utils import make_grid
from PIL import Image
from tqdm import tqdm
from models.unet_cond_base import Unet
from models.vqvae import VQVAE
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from utils.config_utils import *

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def sample(model, scheduler, train_config, diffusion_model_config,
          autoencoder_model_config, diffusion_config, dataset_config, vae, specific_classes=None):
    im_size = dataset_config['im_size'] // 2 ** sum(autoencoder_model_config['down_sample'])
    xt = torch.randn((train_config['num_samples'],
                      autoencoder_model_config['z_channels'],
                      im_size,
                      im_size)).to(device)

    condition_config = get_config_value(diffusion_model_config, key='condition_config', default_value=None)
    assert condition_config is not None, "This sampling script is for class conditional but no conditioning config found"
    condition_types = get_config_value(condition_config, 'condition_types', [])
    assert 'class' in condition_types, "This sampling script is for class conditional but no class condition found in config"
    validate_class_config(condition_config)

    num_classes = condition_config['class_condition_config']['num_classes']
    if specific_classes is not None:
        assert len(specific_classes) == train_config['num_samples'], \
            f"Number of specific classes ({len(specific_classes)}) must match num_samples ({train_config['num_samples']})"
        sample_classes = torch.tensor(specific_classes).to(device)
        print(f"Generating images for specific classes: {specific_classes}")
    else:
        sample_classes = torch.randint(0, num_classes, (train_config['num_samples'],)).to(device)
        print('Generating images for random classes: {}'.format(list(sample_classes.numpy())))

    cond_input = {'class': torch.nn.functional.one_hot(sample_classes, num_classes).to(device)}
    uncond_input = {'class': cond_input['class'] * 0}

    cf_guidance_scale = get_config_value(train_config, 'cf_guidance_scale', 1.0)

    for i in tqdm(reversed(range(diffusion_config['num_timesteps']))):
        t = (torch.ones((xt.shape[0],)) * i).long().to(device)
        noise_pred_cond = model(xt, t, cond_input)

        if cf_guidance_scale > 1:
            noise_pred_uncond = model(xt, t, uncond_input)
            noise_pred = noise_pred_uncond + cf_guidance_scale * (noise_pred_cond - noise_pred_uncond)
        else:
            noise_pred = noise_pred_cond

        xt, x0_pred = scheduler.sample_prev_timestep(xt, noise_pred, torch.as_tensor(i).to(device))

        # Save at 10 evenly spaced steps (approx. every 100 steps, including 0 and 999)
        if i % 100 == 0 or i == 999 or i == 0:
            ims = vae.decode(xt) if i == 0 else x0_pred  # Decode only final image with VQ-VAE
            ims = torch.clamp(ims, -1., 1.).detach().cpu()
            ims = (ims + 1) / 2
            grid = make_grid(ims, nrow=train_config['num_grid_rows'])
            img = torchvision.transforms.ToPILImage()(grid)

            if not os.path.exists(os.path.join(train_config['task_name'], 'cond_class_samples')):
                os.makedirs(os.path.join(train_config['task_name'], 'cond_class_samples'))
            img.save(os.path.join(train_config['task_name'], 'cond_class_samples', f'x0_{i}.png'))
            img.close()

def main(args):
    with open(args.config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
    print(config)

    diffusion_config = config['diffusion_params']
    dataset_config = config['dataset_config']
    diffusion_model_config = config['ldm_params']
    autoencoder_model_config = config['autoencoder_params']
    train_config = config['train_params']

    scheduler = LinearNoiseScheduler(num_timesteps=diffusion_config['num_timesteps'],
                                     beta_start=diffusion_config['beta_start'],
                                     beta_end=diffusion_config['beta_end'])

    model = Unet(im_channels=autoencoder_model_config['z_channels'],
                 model_config=diffusion_model_config).to(device)
    model.eval()
    checkpoint_path = os.path.join(train_config['task_name'], train_config['ldm_ckpt_name'])
    if os.path.exists(checkpoint_path):
        print(f'Loaded U-Net checkpoint from {checkpoint_path}')
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        raise Exception(f'Model checkpoint {checkpoint_path} not found')

    if not os.path.exists(train_config['task_name']):
        os.makedirs(train_config['task_name'])

    vae = VQVAE(im_channels=dataset_config['im_channels'],
                model_config=autoencoder_model_config).to(device)
    vae.eval()
    vae_checkpoint_path = os.path.join(train_config['task_name'],
                                       train_config['vqvae_autoencoder_ckpt_name'])
    if os.path.exists(vae_checkpoint_path):
        print(f'Loaded VQ-VAE checkpoint from {vae_checkpoint_path}')
        vae.load_state_dict(torch.load(vae_checkpoint_path, map_location=device), strict=True)
    else:
        raise Exception(f'VAE checkpoint {vae_checkpoint_path} not found')

    with torch.no_grad():
        specific_classes = args.classes if args.classes else [0, 1, 2, 3]
        sample(model, scheduler, train_config, diffusion_model_config,
               autoencoder_model_config, diffusion_config, dataset_config, vae,
               specific_classes=specific_classes)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate class-conditional mammography images using DDPM')
    parser.add_argument('--config', dest='config_path',
                        default='config/Breast_cls_con.yaml', type=str)
    parser.add_argument('--classes', type=int, nargs='+',
                        help='List of class IDs to generate (e.g., --classes 0 1 2 3)', default=None)
    args = parser.parse_args()
    main(args)
"""
Usage Examples:
Default (One Image Per Class): so totally four images will be generated
bash

python sample_ddpm_class_cond.py
Generates images for classes 0, 1, 2, 3.
Specific Classes:
bash

python sample_ddpm_class_cond.py --classes 0 0 1 1
Generates two Right-CC (0) and two Right-MLO (1) images.
Custom Config:
bash

Copy
python sample_ddpm_class_cond.py --config config/Breast_cls_con.yaml --classes 2 3
Generates one Left-CC (2) and one Left-MLO (3).
python -m tools.sample_ddpm_class_cond --classes 0 0 2 2
"""