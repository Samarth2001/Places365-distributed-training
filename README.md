# Distributed Training for Scene Recognition on Places365

## Overview

This project implements multi-GPU distributed training for scene recognition using PyTorch DistributedDataParallel (DDP) with NCCL backend and optional Automatic Mixed Precision (AMP). The implementation demonstrates strong scaling behavior on the Places365-Standard dataset (1.8M images, 365 scene categories) across NVIDIA V100 GPUs.

**Highlights:**

- 3.51× speedup with 4-GPU DDP (87.8% parallel efficiency)
- 6.29× total speedup combining 4-GPU DDP + AMP
- 2129 img/s peak throughput
- Consistent accuracy (~56% Top-1) across all configurations

## Installation

```bash
git clone https://github.com/yourusername/places365-distributed-training.git
cd places365-distributed-training
pip install -r requirements.txt
```

## Dataset

Download Places365-Standard (256×256) from the [official repository](http://places2.csail.mit.edu/download.html).

```text
data/
├── data_256/
├── val_256/
├── places365_val.txt
└── categories_places365.txt
```

## Usage

Single GPU baseline:

```bash
python train_baseline.py \
    --data-path data/data_256 \
    --val-path data/val_256 \
    --val-labels data/places365_val.txt \
    --epochs 10 \
    --batch-size 256
```

Multi-GPU DDP with AMP:

```bash
torchrun --nproc_per_node=4 train_ddp_amp.py \
    --data-path data/data_256 \
    --val-path data/val_256 \
    --val-labels data/places365_val.txt \
    --epochs 10 \
    --batch-size 256 \
    --amp
```

## Results

Experiments conducted on NVIDIA V100-SXM2 32GB GPUs with NVLink interconnect. Effective batch size: 256.

### DDP Scaling (FP32)

| GPUs | Epoch Time | Speedup | Efficiency | Throughput | Val Top-1 |
|------|------------|---------|------------|------------|-----------|
| 1    | 5331.4s    | 1.00×   | 100.0%     | 336 img/s  | 55.60%    |
| 2    | 2768.1s    | 1.93×   | 96.3%      | 653 img/s  | 56.16%    |
| 4    | 1518.9s    | 3.51×   | 87.8%      | 1187 img/s | 56.32%    |

### DDP + AMP Scaling

| GPUs | Epoch Time | Speedup | AMP Gain | Throughput  | Val Top-1 |
|------|------------|---------|----------|-------------|-----------|
| 1    | 2467.6s    | 2.16×   | 2.16×    | 731 img/s   | 53.23%*   |
| 2    | 1385.6s    | 3.85×   | 1.99×    | 1302 img/s  | 56.24%    |
| 4    | 847.7s     | 6.29×   | 1.79×    | 2129 img/s  | 56.06%    |

*3-epoch run for speedup validation; full training maintains ~56% accuracy.

## Requirements

- Python ≥ 3.8
- PyTorch ≥ 2.0
- CUDA ≥ 11.7
- NCCL ≥ 2.14

## Acknowledgments

This project uses the **Places365-Standard** dataset developed by MIT CSAIL. 

> B. Zhou, A. Lapedriza, A. Khosla, A. Oliva, and A. Torralba. **"Places: A 10 Million Image Database for Scene Recognition."** IEEE Transactions on Pattern Analysis and Machine Intelligence, 2017.

- [Places365 Project Page](http://places2.csail.mit.edu/)
- [Places365 GitHub](https://github.com/CSAILVision/places365)

## License

MIT
