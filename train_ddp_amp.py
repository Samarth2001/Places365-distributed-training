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
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import models
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from PIL import Image

from torch.cuda.amp import autocast, GradScaler


def parse_args():
    parser = argparse.ArgumentParser(description='Places365 DDP Training with AMP')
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
    parser.add_argument('--exp-id', type=str, default='EXP-DDP')
    parser.add_argument('--results-dir', type=str, default=os.path.join('results', 'logs'), help='Metrics output directory.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--print-freq', type=int, default=50)
    parser.add_argument('--amp', action='store_true', help='Enable automatic mixed precision training')
    parser.add_argument('--compile', action='store_true', help='Enable torch.compile for faster training')
    return parser.parse_args()


def setup_distributed():
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    
    if world_size > 1:
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        dist.init_process_group(backend=backend)
    
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for train_ddp_amp.py. Use a GPU node and run via torchrun.")
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def set_seed(seed, rank):
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)


def get_gpu_metrics(local_rank):
    if not torch.cuda.is_available():
        return {'gpu_utilization': 0, 'gpu_memory_used': 0, 'gpu_memory_total': 0}
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits', '-i', str(local_rank)],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(',')
            return {'gpu_utilization': float(parts[0].strip()),
                    'gpu_memory_used': float(parts[1].strip()) / 1024,
                    'gpu_memory_total': float(parts[2].strip()) / 1024}
    except Exception:
        pass
    return {'gpu_utilization': 0, 'gpu_memory_used': torch.cuda.memory_allocated(local_rank) / 1e9,
            'gpu_memory_total': torch.cuda.get_device_properties(local_rank).total_memory / 1e9}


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
            class_name = path_parts[1] if len(path_parts) == 2 else '__'.join(path_parts[1:])
            full_path = data_path / rel_path
            if full_path.exists():
                categories.append((class_id, class_name, full_path, rel_path))
    return sorted(categories, key=lambda x: x[0])


def create_subset_from_categories(categories, subset_path, num_classes, rank):
    subset_path = Path(subset_path)
    subset_name = f'subset_{num_classes}class'
    subset_train_dir = subset_path / subset_name / 'train'
    selected = categories[:num_classes]
    
    if is_main_process(rank):
        if subset_train_dir.exists():
            existing = [d for d in subset_train_dir.iterdir() if d.is_dir()]
            if len(existing) < num_classes:
                shutil.rmtree(subset_path / subset_name, ignore_errors=True)
                subset_train_dir.mkdir(parents=True, exist_ok=True)
                for class_id, class_name, full_path, _ in selected:
                    dest = subset_train_dir / class_name
                    if not dest.exists():
                        try:
                            os.symlink(full_path, dest)
                        except OSError:
                            pass
        else:
            subset_train_dir.mkdir(parents=True, exist_ok=True)
            for class_id, class_name, full_path, _ in selected:
                dest = subset_train_dir / class_name
                try:
                    os.symlink(full_path, dest)
                except OSError:
                    pass
    
    if dist.is_initialized():
        dist.barrier()
    return subset_path / subset_name, selected


def create_full_flat_structure(categories, flat_path, rank):
    flat_path = Path(flat_path)
    flat_train_dir = flat_path / 'train'
    if is_main_process(rank):
        if not flat_train_dir.exists():
            flat_train_dir.mkdir(parents=True, exist_ok=True)
            for class_id, class_name, full_path, _ in categories:
                dest = flat_train_dir / class_name
                if not dest.exists():
                    try:
                        os.symlink(full_path, dest)
                    except OSError:
                        pass
    if dist.is_initialized():
        dist.barrier()
    return flat_path, categories


def get_transforms():
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_transform = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), normalize])
    val_transform = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), normalize])
    return train_transform, val_transform


def create_distributed_dataloaders(args, categories, rank, world_size):
    train_transform, val_transform = get_transforms()
    
    if args.subset:
        data_root, selected_categories = create_subset_from_categories(categories, args.subset_path, args.subset, rank)
    else:
        data_root, selected_categories = create_full_flat_structure(categories, Path(args.subset_path) / 'full_flat', rank)
    
    train_dir = data_root / 'train'
    if is_main_process(rank):
        print(f"Loading data from: {train_dir}")
    
    train_dataset = ImageFolder(str(train_dir), transform=train_transform)
    num_classes = len(train_dataset.classes)
    train_size = len(train_dataset)
    
    # build class id mapping to map the class names to the class ids for the training set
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
            if is_main_process(rank):
                print(f"Loading validation from: {val_path}")
            val_dataset = Places365ValDataset(val_path, val_labels, original_to_new, transform=val_transform)
            val_size = len(val_dataset)
            if val_size > 0:
                use_official_val = True
                if is_main_process(rank):
                    print(f"  Val images: {val_size:,}")
            else:
                val_dataset = None
    
    if val_dataset is None:
        if is_main_process(rank):
            print("Using 90/10 train/val split...")
        total = len(train_dataset)
        train_size = int(0.9 * total)
        val_size = total - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed))
    
    if is_main_process(rank):
        print(f"  Train: {train_size:,}, Val: {val_size:,}, Classes: {num_classes}")
    
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    
    batch_per_gpu = args.batch_size // world_size
    if is_main_process(rank):
        print(f"  Effective batch: {args.batch_size}, Per-GPU: {batch_per_gpu}")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_per_gpu, sampler=train_sampler,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True,
                              persistent_workers=True, prefetch_factor=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_per_gpu, sampler=val_sampler,
                            num_workers=args.num_workers, pin_memory=True,
                            persistent_workers=True, prefetch_factor=2)
    
    actual_train_size = train_size if not use_official_val else len(train_dataset)
    return train_loader, val_loader, train_sampler, num_classes, actual_train_size, val_size, use_official_val


def create_ddp_model(num_classes, local_rank, world_size):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    nn.init.xavier_uniform_(model.fc.weight)
    nn.init.zeros_(model.fc.bias)
    if world_size > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    device = torch.device(f'cuda:{local_rank}')
    model = model.to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    gradient_as_bucket_view=True)
    return model, device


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


 
def train_epoch(model, loader, sampler, criterion, optimizer, device, epoch, rank, world_size, local_rank, args, train_size, scaler=None, use_amp=False):
    model.train()
    sampler.set_epoch(epoch)
    total_loss, total_acc1, total_acc5, n_batches = 0, 0, 0, 0
    gpu_util_samples = []
    
    data_time = 0
    forward_time = 0
    backward_time = 0
    
    start_time = time.time()
    
    for batch_idx, (images, targets) in enumerate(loader):
        data_start = time.time()
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        data_time += time.time() - data_start
        
        fwd_start = time.time()
        with autocast(enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, targets)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        forward_time += time.time() - fwd_start
        
        bwd_start = time.time()
        optimizer.zero_grad()
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        backward_time += time.time() - bwd_start
        
        acc1, acc5 = accuracy(outputs.float(), targets)
        total_loss += loss.item()
        total_acc1 += acc1
        total_acc5 += acc5
        n_batches += 1
        
        if is_main_process(rank) and batch_idx % args.print_freq == 0:
            gpu_metrics = get_gpu_metrics(local_rank)
            gpu_util_samples.append(gpu_metrics['gpu_utilization'])
            amp_str = " [AMP]" if use_amp else ""
            print(f'  Batch [{batch_idx}/{len(loader)}] Loss: {loss.item():.4f} Acc@1: {acc1:.2f}% GPU: {gpu_metrics["gpu_utilization"]:.0f}%{amp_str}')
    
    epoch_time = time.time() - start_time
    avg_loss, avg_acc1, avg_acc5 = total_loss / n_batches, total_acc1 / n_batches, total_acc5 / n_batches
    
    if world_size > 1:
        metrics = torch.tensor([avg_loss, avg_acc1, avg_acc5], device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        metrics /= world_size
        avg_loss, avg_acc1, avg_acc5 = metrics.tolist()
    
    final_gpu = get_gpu_metrics(local_rank)
    return {'loss': avg_loss, 'acc_top1': avg_acc1, 'acc_top5': avg_acc5, 'time': epoch_time,
            'data_time': data_time, 'forward_time': forward_time, 'backward_time': backward_time,
            'gpu_utilization': sum(gpu_util_samples) / len(gpu_util_samples) if gpu_util_samples else final_gpu['gpu_utilization'],
            'gpu_memory_used': final_gpu['gpu_memory_used']}


 
def validate(model, loader, criterion, device, rank, world_size, use_amp=False):
    model.eval()
    total_loss, total_acc1, total_acc5, n_batches = 0, 0, 0, 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with autocast(enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, targets)
            acc1, acc5 = accuracy(outputs.float(), targets)
            total_loss += loss.item()
            total_acc1 += acc1
            total_acc5 += acc5
            n_batches += 1
    
    avg_loss, avg_acc1, avg_acc5 = total_loss / n_batches, total_acc1 / n_batches, total_acc5 / n_batches
    
    if world_size > 1:
        metrics = torch.tensor([avg_loss, avg_acc1, avg_acc5], device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        metrics /= world_size
        avg_loss, avg_acc1, avg_acc5 = metrics.tolist()
    
    return {'loss': avg_loss, 'acc_top1': avg_acc1, 'acc_top5': avg_acc5}


def save_checkpoint(model, optimizer, scheduler, epoch, epoch_data, args, rank, is_best=False, scaler=None):
    if not is_main_process(rank) or not args.checkpoint_dir:
        return
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch_data': epoch_data,
        'args': vars(args)
    }
    if scaler is not None:
        checkpoint['scaler_state_dict'] = scaler.state_dict()
    
    latest_path = checkpoint_dir / f'{args.exp_id}_latest.pt'
    torch.save(checkpoint, latest_path)
    
    if is_best:
        best_path = checkpoint_dir / f'{args.exp_id}_best.pt'
        shutil.copy(latest_path, best_path)
        print(f"  New best model saved: {best_path}")


class DDPMetricsLogger:
    def __init__(self, args, rank, world_size, num_classes, train_size, val_size, use_official_val):
        self.args = args
        self.rank = rank
        self.world_size = world_size
        self.num_classes = num_classes
        self.train_size = train_size
        self.val_size = val_size
        self.use_official_val = use_official_val
        self.history = []
        self.start_time = time.time()
        
        if is_main_process(rank) and args.results_dir:
            Path(args.results_dir).mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.csv_path = Path(args.results_dir) / f'{args.exp_id}_{timestamp}.csv'
            self.json_path = Path(args.results_dir) / f'{args.exp_id}_{timestamp}.json'
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['epoch', 'train_loss', 'train_acc1', 'train_acc5', 'val_loss', 'val_acc1', 'val_acc5',
                               'epoch_time', 'data_time', 'forward_time', 'backward_time', 'throughput',
                               'gpu_utilization', 'gpu_memory_gb', 'lr'])
    
    def log_epoch(self, epoch, train_m, val_m, lr):
        throughput = self.train_size / train_m['time']
        row = {'epoch': epoch, 'train_loss': round(train_m['loss'], 4),
               'train_acc1': round(train_m['acc_top1'], 2), 'train_acc5': round(train_m['acc_top5'], 2),
               'val_loss': round(val_m['loss'], 4),
               'val_acc1': round(val_m['acc_top1'], 2), 'val_acc5': round(val_m['acc_top5'], 2),
               'epoch_time': round(train_m['time'], 1),
               'data_time': round(train_m['data_time'], 1),
               'forward_time': round(train_m['forward_time'], 1),
               'backward_time': round(train_m['backward_time'], 1),
               'throughput': round(throughput, 1),
               'gpu_utilization': round(train_m['gpu_utilization'], 1),
               'gpu_memory_gb': round(train_m['gpu_memory_used'], 2), 'lr': lr}
        self.history.append(row)
        if is_main_process(self.rank):
            with open(self.csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row.values())
        return row
    
    def save_summary(self, use_amp=False):
        if not is_main_process(self.rank):
            return None
        total_time = time.time() - self.start_time
        summary = {
            'experiment_id': self.args.exp_id, 'timestamp': datetime.now().isoformat(),
            'config': {'num_gpus': self.world_size, 'batch_size_per_gpu': self.args.batch_size // self.world_size,
                      'effective_batch_size': self.args.batch_size, 'lr': self.args.lr, 'epochs': self.args.epochs,
                      'num_classes': self.num_classes, 'train_size': self.train_size, 'val_size': self.val_size,
                      'use_official_val': self.use_official_val, 'num_workers': self.args.num_workers,
                      'mixed_precision': use_amp},  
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
    rank, world_size, local_rank = setup_distributed()
    set_seed(args.seed, rank)
    
    scaler = GradScaler() if args.amp else None
    use_amp = args.amp
    
    if is_main_process(rank):
        print("\n" + "="*60)
        print(f"PLACES365 DDP TRAINING - {world_size} GPU(s)")
        if use_amp:
            print("Mixed Precision (AMP): ENABLED")
        if args.compile:
            print("torch.compile: ENABLED")
        print("="*60)
        print(f"Experiment: {args.exp_id}, Rank: {rank}, World: {world_size}")
    
    if args.categories_file:
        cat_file = Path(args.categories_file)
    else:
        cat_file = Path(args.data_path).parent / 'categories_places365.txt'
    
    if not cat_file.exists():
        if is_main_process(rank):
            print(f"ERROR: {cat_file} not found")
        cleanup_distributed()
        sys.exit(1)
    
    if is_main_process(rank):
        print(f"Categories: {cat_file}")
    
    categories = load_categories(cat_file, args.data_path)
    if is_main_process(rank):
        print(f"Found {len(categories)} categories")
    
    train_loader, val_loader, train_sampler, num_classes, train_size, val_size, use_official_val = \
        create_distributed_dataloaders(args, categories, rank, world_size)
    
    model, device = create_ddp_model(num_classes, local_rank, world_size)
    
    if args.compile:
        if is_main_process(rank):
            print("Applying torch.compile() for optimized execution...")
        model = torch.compile(model)    
    
    if is_main_process(rank):
        print(f"\nModel: ResNet-50 (SyncBatchNorm), GPU: {torch.cuda.get_device_name(local_rank)}")
        print(f"Val source: {'Official places365_val.txt' if use_official_val else '90/10 split'}")
        print("="*60)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    start_epoch = 1
    if args.resume:
        if os.path.isfile(args.resume):
            if is_main_process(rank):
                print(f"\nLoading checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            if hasattr(model, 'module'):
                model.module.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            if scaler is not None and 'scaler_state_dict' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
            if is_main_process(rank):
                print(f"Resumed from epoch {checkpoint['epoch']}, starting epoch {start_epoch}")
        else:
            if is_main_process(rank):
                print(f"WARNING: Checkpoint not found: {args.resume}")
    
    logger = DDPMetricsLogger(args, rank, world_size, num_classes, train_size, val_size, use_official_val)
    
    best_acc = 0.0
    for epoch in range(start_epoch, args.epochs + 1):
        if is_main_process(rank):
            amp_str = " [AMP]" if use_amp else ""
            print(f"\n{'='*50}\nEPOCH {epoch}/{args.epochs} (LR: {scheduler.get_last_lr()[0]:.6f}){amp_str}\n{'='*50}")
            print("\nTraining:")
        
        train_metrics = train_epoch(model, train_loader, train_sampler, criterion, optimizer,
                                    device, epoch, rank, world_size, local_rank, args, train_size,
                                    scaler=scaler, use_amp=use_amp)
        if is_main_process(rank):
            print("\nValidating:")
        val_metrics = validate(model, val_loader, criterion, device, rank, world_size, use_amp=use_amp)
        
        scheduler.step()
        epoch_data = logger.log_epoch(epoch, train_metrics, val_metrics, scheduler.get_last_lr()[0])
        
        if is_main_process(rank):
            print(f"\nEpoch {epoch} Summary:")
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc@1: {train_metrics['acc_top1']:.2f}%")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc@1: {val_metrics['acc_top1']:.2f}%, Acc@5: {val_metrics['acc_top5']:.2f}%")
            print(f"  Time: {train_metrics['time']:.1f}s | Data: {train_metrics['data_time']:.1f}s ({100*train_metrics['data_time']/train_metrics['time']:.1f}%) | Fwd: {train_metrics['forward_time']:.1f}s ({100*train_metrics['forward_time']/train_metrics['time']:.1f}%) | Bwd: {train_metrics['backward_time']:.1f}s ({100*train_metrics['backward_time']/train_metrics['time']:.1f}%)")
            print(f"  Throughput: {epoch_data['throughput']:.1f} img/s | GPU: {train_metrics['gpu_utilization']:.0f}% util, {train_metrics['gpu_memory_used']:.1f} GB")
        
        is_best = val_metrics['acc_top1'] > best_acc
        if is_best:
            best_acc = val_metrics['acc_top1']
        save_checkpoint(model, optimizer, scheduler, epoch, epoch_data, args, rank, is_best, scaler=scaler)
        
        if dist.is_initialized():
            dist.barrier()
    
    if is_main_process(rank):
        amp_str = " with AMP" if use_amp else ""
        print("\n" + "="*60 + f"\nDDP TRAINING COMPLETE{amp_str}\n" + "="*60)
        summary = logger.save_summary(use_amp=use_amp)
        print(f"\nFinal ({world_size} GPUs{amp_str}): Time={summary['results']['total_time_hours']:.2f}h, "
              f"Throughput={summary['results']['avg_throughput']:.1f} img/s, Best Val Acc@1={summary['results']['best_val_acc1']:.2f}%")
    
    cleanup_distributed()


if __name__ == '__main__':
    main()
