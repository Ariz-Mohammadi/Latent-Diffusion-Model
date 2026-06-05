# scripts/make_latent_map.py
import os
import yaml
from dataset.mammography_clmk_dataset import MammographyClsconDataset

# 1) Load your config to get the same paths
cfg = yaml.safe_load(open('config/Breast_clmk.yaml'))
d_cfg = cfg['dataset_config']
t_cfg = cfg['train_params']
latent_dir = t_cfg['vqvae_latent_dir_name']

# 2) Instantiate the dataset (no latents needed here)
ds = MammographyClsconDataset(
    split='train',
    im_path = d_cfg['im_path'],
    im_size = d_cfg['im_size'],
    im_channels = d_cfg['im_channels'],
    use_latents=False
)

# 3) Write the TSV
os.makedirs(latent_dir, exist_ok=True)
map_path = os.path.join(latent_dir, 'latent_index_map.tsv')
with open(map_path, 'w') as f:
    f.write('idx\timage_path\n')
    for idx, img_path in enumerate(ds.images):
        f.write(f'{idx}\t{img_path}\n')

print(f"Wrote index map with {len(ds)} entries to {map_path}")
