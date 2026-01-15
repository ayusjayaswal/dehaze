import numpy as np
import os
from pathlib import Path
from collections import defaultdict

base_path = Path('./data')
train_path = base_path / 'train'
clear_path = base_path / 'clear'
test_path = base_path / 'test'

stats = {
    'train': defaultdict(list),
    'clear': defaultdict(list),
    'test': defaultdict(list)
}

image_ids = set()
hazy_samples_per_id = defaultdict(int)

if train_path.exists():
    train_files = sorted(train_path.glob('*.npy'))
    total_train = len(train_files)
    for idx, file in enumerate(train_files, 1):
        print(f"[{idx}/{total_train}] Analyzing train samples", end='\r')
        data = np.load(file)
        stats['train']['shapes'].append(data.shape)
        stats['train']['dtypes'].append(str(data.dtype))
        stats['train']['sizes'].append(data.nbytes / (1024**2))
        stats['train']['value_ranges'].append((data.min(), data.max()))
        
        parts = file.stem.split('_')
        if len(parts) == 2:
            image_id = parts[0]
            image_ids.add(image_id)
            hazy_samples_per_id[image_id] += 1
    print()

if clear_path.exists():
    clear_files = sorted(clear_path.glob('*.npy'))
    total_clear = len(clear_files)
    for idx, file in enumerate(clear_files, 1):
        print(f"[{idx}/{total_clear}] Analyzing clear samples", end='\r')
        data = np.load(file)
        stats['clear']['shapes'].append(data.shape)
        stats['clear']['dtypes'].append(str(data.dtype))
        stats['clear']['sizes'].append(data.nbytes / (1024**2))
        stats['clear']['value_ranges'].append((data.min(), data.max()))
    print()

if test_path.exists():
    test_files = sorted(test_path.glob('*.npy'))
    total_test = len(test_files)
    for idx, file in enumerate(test_files, 1):
        print(f"[{idx}/{total_test}] Analyzing test samples", end='\r')
        data = np.load(file)
        stats['test']['shapes'].append(data.shape)
        stats['test']['dtypes'].append(str(data.dtype))
        stats['test']['sizes'].append(data.nbytes / (1024**2))
        stats['test']['value_ranges'].append((data.min(), data.max()))
    print()

with open(base_path / 'card.txt', 'w') as f:
    f.write("HSI DEHAZING DATASET CARD\n\n")
    
    for split_name, split_stats in stats.items():
        if not split_stats['shapes']:
            continue
            
        f.write(f"\n{split_name.upper()} SPLIT\n\n")
        
        if split_name == 'train':
            f.write(f"Directory: {train_path}\n")
        elif split_name == 'clear':
            f.write(f"Directory: {clear_path}\n")
        elif split_name == 'test':
            f.write(f"Directory: {test_path}\n")
        
        f.write(f"Number of samples: {len(split_stats['shapes'])}\n")
        
        if split_stats['shapes']:
            unique_shapes = set(split_stats['shapes'])
            f.write(f"Image shapes: {unique_shapes}\n")
            
            unique_dtypes = set(split_stats['dtypes'])
            f.write(f"Data types: {unique_dtypes}\n")
            
            total_size = sum(split_stats['sizes'])
            avg_size = total_size / len(split_stats['sizes'])
            f.write(f"Total size: {total_size:.2f} MB\n")
            f.write(f"Average file size: {avg_size:.2f} MB\n")
            
            if split_stats['value_ranges']:
                all_mins = [r[0] for r in split_stats['value_ranges']]
                all_maxs = [r[1] for r in split_stats['value_ranges']]
                f.write(f"Value range: [{min(all_mins):.4f}, {max(all_maxs):.4f}]\n")
    
    if image_ids:
        f.write(f"\n\nDATASET STRUCTURE\n\n")
        f.write(f"Number of unique image IDs: {len(image_ids)}\n")
        f.write(f"Number of clear reference images: {len(stats['clear']['shapes'])}\n")
        
        samples_per_id = list(hazy_samples_per_id.values())
        f.write(f"Hazy samples per ID - Min: {min(samples_per_id)}, Max: {max(samples_per_id)}, Avg: {sum(samples_per_id)/len(samples_per_id):.2f}\n")

print("Dataset card created at ./data/card.txt")
