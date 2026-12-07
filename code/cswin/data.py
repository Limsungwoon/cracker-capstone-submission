"""BCL256 input for ImageNet-transfer training: RGB /255 then ImageNet mean/std. Train/Validation ONLY."""
from pathlib import Path
import shutil
from tqdm.auto import tqdm
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

EXPECTED = {'train': 8789, 'validation': 1099, 'test': 1098}
IMAGENET_MEAN = torch.tensor([.485,.456,.406], dtype=torch.float32).reshape(3,1,1)
IMAGENET_STD = torch.tensor([.229,.224,.225], dtype=torch.float32).reshape(3,1,1)


def get_pairs(folder, expected):
    folder = Path(folder)
    img = {f.stem: f for f in (folder / 'img').glob('*.jpg')}
    mask = {f.stem: f for f in (folder / 'lbl').glob('*.png')}
    if set(img) != set(mask):
        raise ValueError(f'Image/mask mismatch: {folder}; images={len(img)}, masks={len(mask)}')
    if len(img) != expected:
        raise ValueError(f'Unexpected file count at {folder}: {len(img)} (expected {expected})')
    return [(img[key], mask[key], key) for key in sorted(img)]


def prepare_local(data_root, cache_root, splits=('train', 'validation')):
    data_root, cache_root = Path(data_root), Path(cache_root)
    for split in splits:
        source = data_root / split
        pairs = get_pairs(source, EXPECTED[split])
        target = cache_root / split
        if target.is_dir():
            try:
                get_pairs(target, EXPECTED[split])
                src_stems = {p[2] for p in pairs}
                local_stems = {p[2] for p in get_pairs(target, EXPECTED[split])}
                if src_stems == local_stems:
                    print('[cache reused]', target, flush=True)
                    continue
            except ValueError:
                pass
            shutil.rmtree(target)
        print('[copy Drive -> Colab local]', split, 'images + masks', flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + '_incomplete')
        if temporary.exists():
            shutil.rmtree(temporary)
        (temporary/'img').mkdir(parents=True,exist_ok=True)
        (temporary/'lbl').mkdir(parents=True,exist_ok=True)
        for img,mask,stem in tqdm(pairs, desc=f'Cache {split}', dynamic_ncols=True, mininterval=2):
            shutil.copy2(img, temporary/'img'/img.name)
            shutil.copy2(mask, temporary/'lbl'/mask.name)
        get_pairs(temporary, EXPECTED[split])
        temporary.rename(target)
        get_pairs(target, EXPECTED[split])


class BCLDataset(Dataset):
    def __init__(self, root, split):
        self.pairs = get_pairs(Path(root) / split, EXPECTED[split])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        ip, mp, stem = self.pairs[index]
        with Image.open(ip) as im:
            x = np.array(im.convert('RGB'), dtype=np.float32) / 255.0
        with Image.open(mp) as im:
            y = np.array(im.convert('L'), dtype=np.uint8)
        if x.shape != (256, 256, 3) or y.shape != (256, 256):
            raise ValueError(f'Wrong spatial resolution {stem}: image={x.shape}, mask={y.shape}')
        tensor_x = torch.from_numpy(x).permute(2,0,1).contiguous()
        tensor_x = (tensor_x - IMAGENET_MEAN) / IMAGENET_STD
        return (tensor_x,
                torch.from_numpy((y > 127).astype(np.float32)).unsqueeze(0), stem)


def make_loader(root, split, batch_size=4, workers=2, seed=42):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(BCLDataset(root, split), batch_size=batch_size,
                      shuffle=(split == 'train'), generator=generator,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      drop_last=False, persistent_workers=(workers > 0))
