import os
import sys
import time
import json
import argparse
import shutil
import csv
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description='Places365 Baseline Training')
    parser.add_argument('--data-path', type=str, required=True)
    parser.add_argument('--val-path', type=str, default=None)
    parser.add_argument('--val-labels', type=str, default=None)
    parser.add_argument('--categories-file', type=str, default=None)
    parser.add_argument('--subset', type=int, default=None)
    parser.add_argument(
        '--subset-path',
        type=str,
        default='data',
        help='Directory used for generated subset/full_flat symlink structure (recommended: inside ignored data/).'
    )
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints', help='Checkpoint output directory.')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--exp-id', type=str, default='EXP-1A')
    parser.add_argument('--results-dir', type=str, default=os.path.join('results', 'logs'), help='Metrics output directory.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--print-freq', type=int, default=50)
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_gpu_metrics():
    if not torch.cuda.is_available():
        return {'gpu_utilization': 0, 'gpu_memory_used': 0, 'gpu_memory_total': 0}
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits', '-i', str(torch.cuda.current_device())],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(',')
            return {
                'gpu_utilization': float(parts[0].strip()),
                'gpu_memory_used': float(parts[1].strip()) / 1024,
                'gpu_memory_total': float(parts[2].strip()) / 1024
            }
    except Exception:
        pass
    return {
        'gpu_utilization': 0,
        'gpu_memory_used': torch.cuda.memory_allocated() / 1e9,
        'gpu_memory_total': torch.cuda.get_device_properties(0).total_memory / 1e9
    }


class Places365ValDataset(Dataset):
    def __init__(self, val_path, val_labels_file, class_to_idx, transform=None):
        self.val_path = Path(val_path)
        self.transform = transform
        self.samples = []
        with open(val_labels_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    img_name = parts[0]
                    original_class_id = int(parts[1])
                    if original_class_id in class_to_idx:
                        img_path = self.val_path / img_name
                        if img_path.exists():
                            self.samples.append((img_path, class_to_idx[original_class_id]))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def load_categories(categories_file, data_path):
    # parse categories file and build category list to get the class names and paths for the training set for creating symlinks to the training set 
    categories = []
    data_path = Path(data_path)
    with open(categories_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(' ', 1)
            if len(parts) != 2:
                continue
            cat_path, class_id = parts
            class_id = int(class_id)
            rel_path = cat_path.lstrip('/')
            path_parts = rel_path.split('/')
            if len(path_parts) == 2:
                class_name = path_parts[1]
            else:
                class_name = '__'.join(path_parts[1:])
            full_path = data_path / rel_path
            if full_path.exists():
                categories.append((class_id, class_name, full_path, rel_path))
    return sorted(categories, key=lambda x: x[0])


def create_subset_from_categories(categories, subset_path, num_classes):
    subset_path = Path(subset_path)
    subset_name = f'subset_{num_classes}class'
    subset_train_dir = subset_path / subset_name / 'train'
    selected = categories[:num_classes]
    
    if subset_train_dir.exists():
        existing = [d for d in subset_train_dir.iterdir() if d.is_dir()]
        if len(existing) >= num_classes:
            print(f"Subset exists: {subset_train_dir} ({len(existing)} classes)")
            return subset_path / subset_name, selected
        shutil.rmtree(subset_path / subset_name, ignore_errors=True)
    
    print(f"\nCreating {num_classes}-class subset...")
    subset_train_dir.mkdir(parents=True, exist_ok=True)
    total_train = 0
    for class_id, class_name, full_path, rel_path in selected:
        dest = subset_train_dir / class_name
        try:
            os.symlink(full_path, dest)
            num_imgs = len([f for f in full_path.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
            total_train += num_imgs
        except OSError:
            pass
    print(f"  Train: {num_classes} classes, {total_train:,} images")
    return subset_path / subset_name, selected


def create_full_flat_structure(categories, flat_path):
    flat_path = Path(flat_path)
    flat_train_dir = flat_path / 'train'
    if not flat_train_dir.exists():
        flat_train_dir.mkdir(parents=True, exist_ok=True)
        for class_id, class_name, full_path, rel_path in categories:
            dest = flat_train_dir / class_name
            if not dest.exists():
                try:
                    os.symlink(full_path, dest)
                except OSError:
                    pass
        print(f"Created train structure: {len(categories)} classes")
    return flat_path, categories


def get_transforms():
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_transform = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        normalize,
    ])
    val_transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        normalize,
    ])
    return train_transform, val_transform


def create_dataloaders(args, categories):
    train_transform, val_transform = get_transforms()
    
    if args.subset:
        data_root, selected_categories = create_subset_from_categories(categories, args.subset_path, args.subset)
    else:
        data_root, selected_categories = create_full_flat_structure(categories, Path(args.subset_path) / 'full_flat')
    
    train_dir = data_root / 'train'
    print(f"\nLoading training data from: {train_dir}")
    train_dataset = ImageFolder(str(train_dir), transform=train_transform)
    num_classes = len(train_dataset.classes)
    train_size = len(train_dataset)
    print(f"  Train images: {train_size:,}, Classes: {num_classes}")
    
    folder_to_idx = train_dataset.class_to_idx
    original_to_new = {}
    for class_id, class_name, _, _ in selected_categories:
        if class_name in folder_to_idx:
            original_to_new[class_id] = folder_to_idx[class_name]
    
    use_official_val = False
    val_dataset = None
    
    if args.val_path and args.val_labels:
        val_path = Path(args.val_path)
        val_labels = Path(args.val_labels)
        if val_path.exists() and val_labels.exists():
            print(f"\nLoading validation from: {val_path}")
            print(f"  Labels: {val_labels}")
            val_dataset = Places365ValDataset(val_path, val_labels, original_to_new, transform=val_transform)
            val_size = len(val_dataset)
            if val_size > 0:
                print(f"  Val images: {val_size:,}")
                use_official_val = True
            else:
                val_dataset = None
    
    if val_dataset is None:
        print("\nUsing 90/10 train/val split...")
        total = len(train_dataset)
        train_size = int(0.9 * total)
        val_size = total - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(args.seed)
        )
        print(f"  Train: {train_size:,}, Val: {val_size:,}")
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=False, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=False)
    
    actual_train_size = train_size if not use_official_val else len(train_dataset)
    return train_loader, val_loader, num_classes, actual_train_size, val_size, use_official_val


def create_model(num_classes):
    print(f"\nCreating ResNet-50 (pretrained, {num_classes} classes)")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    nn.init.xavier_uniform_(model.fc.weight)
    nn.init.zeros_(model.fc.bias)
    return model


def accuracy(output, target, topk=(1, 5)):
    with torch.no_grad():
        maxk = min(max(topk), output.size(1))
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            if k <= output.size(1):
                correct_k = correct[:k].reshape(-1).float().sum(0)
                res.append(correct_k.mul_(100.0 / batch_size).item())
            else:
                res.append(0.0)
        return res

def train_epoch(model, loader, criterion, optimizer, device, epoch, args, train_size):
    model.train()
    total_loss, total_acc1, total_acc5, n_batches = 0, 0, 0, 0
    gpu_util_samples = []
    
    data_time = 0
    forward_time = 0
    backward_time = 0
    
    start_time = time.time()
    data_start = time.time()
    
    for batch_idx, (images, targets) in enumerate(loader):
        data_start_batch = time.time()
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        data_time += time.time() - data_start_batch
        
        fwd_start = time.time()
        outputs = model(images)
        loss = criterion(outputs, targets)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        forward_time += time.time() - fwd_start
        
        bwd_start = time.time()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        backward_time += time.time() - bwd_start
        
        acc1, acc5 = accuracy(outputs, targets)
        total_loss += loss.item()
        total_acc1 += acc1
        total_acc5 += acc5
        n_batches += 1
        
        if batch_idx % args.print_freq == 0:
            gpu_metrics = get_gpu_metrics()
            gpu_util_samples.append(gpu_metrics['gpu_utilization'])
            print(f'  Batch [{batch_idx}/{len(loader)}] Loss: {loss.item():.4f} Acc@1: {acc1:.2f}% GPU: {gpu_metrics["gpu_utilization"]:.0f}%')
    
    epoch_time = time.time() - start_time
    final_gpu = get_gpu_metrics()
    return {
        'loss': total_loss / n_batches,
        'acc_top1': total_acc1 / n_batches,
        'acc_top5': total_acc5 / n_batches,
        'time': epoch_time,
        'data_time': data_time,
        'forward_time': forward_time,
        'backward_time': backward_time,
        'gpu_utilization': sum(gpu_util_samples) / len(gpu_util_samples) if gpu_util_samples else 0,
        'gpu_memory_used': final_gpu['gpu_memory_used']
    }


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_acc1, total_acc5, n_batches = 0, 0, 0, 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, targets)
            acc1, acc5 = accuracy(outputs, targets)
            total_loss += loss.item()
            total_acc1 += acc1
            total_acc5 += acc5
            n_batches += 1
    return {'loss': total_loss / n_batches, 'acc_top1': total_acc1 / n_batches, 'acc_top5': total_acc5 / n_batches}


def save_checkpoint(model, optimizer, scheduler, epoch, metrics, args, is_best=False):
    ckpt_dir = Path(args.checkpoint_dir) / args.exp_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {'epoch': epoch, 'model_state_dict': model.state_dict(),
             'optimizer_state_dict': optimizer.state_dict(),
             'scheduler_state_dict': scheduler.state_dict(), 'metrics': metrics}
    torch.save(state, ckpt_dir / f'epoch_{epoch}.pt')
    if is_best:
        torch.save(state, ckpt_dir / 'best.pt')
        print(f'  New best model saved')
    for old in sorted(ckpt_dir.glob('epoch_*.pt'))[:-3]:
        old.unlink()


class MetricsLogger:
    def __init__(self, args, num_classes, train_size, val_size, use_official_val):
        self.args = args
        self.results_dir = Path(args.results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.csv_path = self.results_dir / f'{args.exp_id}_{timestamp}.csv'
        self.json_path = self.results_dir / f'{args.exp_id}_{timestamp}.json'
        self.history = []
        self.start_time = time.time()
        self.num_classes = num_classes
        self.train_size = train_size
        self.val_size = val_size
        self.use_official_val = use_official_val
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'train_acc1', 'train_acc5', 'val_loss', 'val_acc1', 'val_acc5',
                            'epoch_time', 'data_time', 'forward_time', 'backward_time', 'throughput', 'gpu_utilization', 'gpu_memory_gb', 'lr'])
    
    def log_epoch(self, epoch, train_m, val_m, lr):
        throughput = self.train_size / train_m['time']
        row = {'epoch': epoch, 'train_loss': round(train_m['loss'], 4), 'train_acc1': round(train_m['acc_top1'], 2),
               'train_acc5': round(train_m['acc_top5'], 2), 'val_loss': round(val_m['loss'], 4),
               'val_acc1': round(val_m['acc_top1'], 2), 'val_acc5': round(val_m['acc_top5'], 2),
               'epoch_time': round(train_m['time'], 1),
               'data_time': round(train_m['data_time'], 1),
               'forward_time': round(train_m['forward_time'], 1),
               'backward_time': round(train_m['backward_time'], 1),
               'throughput': round(throughput, 1),
               'gpu_utilization': round(train_m['gpu_utilization'], 1),
               'gpu_memory_gb': round(train_m['gpu_memory_used'], 2), 'lr': lr}
        self.history.append(row)
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row.values())
        return row
    
    def save_summary(self):
        total_time = time.time() - self.start_time
        summary = {
            'experiment_id': self.args.exp_id, 'timestamp': datetime.now().isoformat(),
            'config': {'num_gpus': 1, 'batch_size': self.args.batch_size, 'lr': self.args.lr,
                      'epochs': self.args.epochs, 'num_classes': self.num_classes,
                      'train_size': self.train_size, 'val_size': self.val_size,
                      'use_official_val': self.use_official_val, 'num_workers': self.args.num_workers},
            'results': {
                'total_time_seconds': round(total_time, 1), 'total_time_hours': round(total_time / 3600, 3),
                'avg_epoch_time': round(sum(h['epoch_time'] for h in self.history) / len(self.history), 1),
                'avg_data_time': round(sum(h['data_time'] for h in self.history) / len(self.history), 1),
                'avg_forward_time': round(sum(h['forward_time'] for h in self.history) / len(self.history), 1),
                'avg_backward_time': round(sum(h['backward_time'] for h in self.history) / len(self.history), 1),
                'avg_throughput': round(sum(h['throughput'] for h in self.history) / len(self.history), 1),
                'avg_gpu_utilization': round(sum(h['gpu_utilization'] for h in self.history) / len(self.history), 1),
                'max_gpu_memory_gb': round(max(h['gpu_memory_gb'] for h in self.history), 2),
                'best_val_acc1': round(max(h['val_acc1'] for h in self.history), 2),
                'best_val_acc5': round(max(h['val_acc5'] for h in self.history), 2),
                'final_val_acc1': round(self.history[-1]['val_acc1'], 2)},
            'history': self.history
        }
        with open(self.json_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\nResults saved:\n  CSV: {self.csv_path}\n  JSON: {self.json_path}")
        return summary


def main():
    args = parse_args()
    set_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    if args.categories_file:
        cat_file = Path(args.categories_file)
    else:
        cat_file = Path(args.data_path).parent / 'categories_places365.txt'
    
    if not cat_file.exists():   
        print(f"ERROR: {cat_file} not found")
        sys.exit(1)
    print(f"\nCategories file: {cat_file}")
    categories = load_categories(cat_file, args.data_path)
    print(f"Found {len(categories)} categories")
    
    train_loader, val_loader, num_classes, train_size, val_size, use_official_val = create_dataloaders(args, categories)
    
   
    print(f"EXPERIMENT: {args.exp_id}")
    print(f"Classes: {num_classes}, Train: {train_size:,}, Val: {val_size:,}")
    print(f"Val source: {'Official places365_val.txt' if use_official_val else '90/10 split'}")
    print(f"Batch: {args.batch_size}, Epochs: {args.epochs}, LR: {args.lr}")
   
    
    model = create_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    start_epoch = 1
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"\nLoading checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            print(f"Resumed from epoch {checkpoint['epoch']}, starting epoch {start_epoch}")
        else:
            print(f"WARNING: Checkpoint not found: {args.resume}")
    
    logger = MetricsLogger(args, num_classes, train_size, val_size, use_official_val)
    
    best_acc = 0.0
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n{'='*50}\nEPOCH {epoch}/{args.epochs} (LR: {scheduler.get_last_lr()[0]:.6f})\n{'='*50}")
        
        print("\nTraining:")
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch, args, train_size)
        
        print("\nValidating:")
        val_metrics = validate(model, val_loader, criterion, device)
        
        scheduler.step()
        epoch_data = logger.log_epoch(epoch, train_metrics, val_metrics, scheduler.get_last_lr()[0])
        
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc@1: {train_metrics['acc_top1']:.2f}%")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc@1: {val_metrics['acc_top1']:.2f}%, Acc@5: {val_metrics['acc_top5']:.2f}%")
        print(f"  Time: {train_metrics['time']:.1f}s | Data: {train_metrics['data_time']:.1f}s ({100*train_metrics['data_time']/train_metrics['time']:.1f}%) | Fwd: {train_metrics['forward_time']:.1f}s ({100*train_metrics['forward_time']/train_metrics['time']:.1f}%) | Bwd: {train_metrics['backward_time']:.1f}s ({100*train_metrics['backward_time']/train_metrics['time']:.1f}%)")
        print(f"  Throughput: {epoch_data['throughput']:.1f} img/s | GPU: {train_metrics['gpu_utilization']:.0f}% util, {train_metrics['gpu_memory_used']:.1f} GB")
        
        is_best = val_metrics['acc_top1'] > best_acc
        if is_best:
            best_acc = val_metrics['acc_top1']
        save_checkpoint(model, optimizer, scheduler, epoch, epoch_data, args, is_best)
    
    print("\nTRAINING COMPLETEn")
    summary = logger.save_summary()
    print(f"\nFinal: Time={summary['results']['total_time_hours']:.2f}h, Throughput={summary['results']['avg_throughput']:.1f} img/s, Best Val Acc@1={summary['results']['best_val_acc1']:.2f}%")


if __name__ == '__main__':
    main()
