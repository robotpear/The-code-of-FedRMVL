# FedRMVL Demo

A PyTorch demo for federated robust multi-view learning with Dempster-Shafer evidence fusion.

This project trains one client model per view, combines per-view evidence on the server side, and evaluates multi-view classification performance under noisy-view settings.

## Project Structure

- `fed_train.py`: main training and evaluation entry.
- `client.py`: client-side models (`MLP` or `ResNet18`) and evidence-based losses.
- `server.py`: server-side evidence fusion and global model definition.
- `data2.py`: clean multi-view dataset loader from `.mat` files.
- `singlenoise.py`: single-view noisy loader (used to inject Gaussian noise into one view).
- `robust.py`, `ps.py`: plotting scripts for robustness and parameter-sensitivity figures.
- `datasets/`: MATLAB `.mat` datasets.
- `loss curve/`: output directory for saved training curves.

## Environment

Recommended:

- Python 3.8+
- PyTorch (CUDA build if using GPU)
- torchvision
- numpy
- scipy
- scikit-learn
- matplotlib

Install dependencies:

```bash
pip install torch torchvision numpy scipy scikit-learn matplotlib
```

## Data Format

Each dataset is loaded from `datasets/<name>.mat` and is expected to contain:

- `x1_train`, `x2_train`, ..., `xV_train`
- `x1_test`, `x2_test`, ..., `xV_test`
- `gt_train`, `gt_test`

Where `V` is the number of views. Labels can be 1-based or 0-based; the loader normalizes them to 0-based indices.

## Quick Start

Run training:

```bash
python fed_train.py
```

By default, the script uses `reuters_1200` and injects Gaussian noise into view 1 for training.

## Main Hyperparameters

`fed_train.py` supports these key arguments:

- `--train_bs`: train batch size (default: `256`)
- `--test_bs`: test batch size (default: `240`)
- `--cepochs`: local client epochs per communication round (default: `1`)
- `--sepochs`: server epochs (defined but not actively used in the main loop)
- `--epochs`: outer training epochs (default: `1`)
- `--cm`: communication rounds per epoch (default: `200`)
- `--lr`: learning rate (default: `0.005`)
- `--lambda-epochs`: annealing length for evidential regularization (default: `1000`)
- `--client-backbone`: `mlp` or `resnet18` (default: `mlp`)
- `--resnet-in-channels`: input channels for ResNet18 path
- `--resnet-spatial-size`: reshaped spatial size before ResNet18
- `--resnet-pretrained`: use ImageNet-pretrained ResNet18

Example:

```bash
python fed_train.py --epochs 50 --cm 100 --cepochs 1 --client-backbone mlp
```

## Switching Datasets

Dataset selection is currently done inside `fed_train.py` by editing the dataset block in `__main__`:

- `args.data_name`
- `args.data_path`
- `args.classnum`
- `args.dims`

Predefined blocks are included for:

- `handwritten_6views`
- `Caltech101-20`
- `Scene-15`
- `Cifar10_all`
- `Caltech101-all`
- `CiteSeer`
- `NUSWIDEOBJ`
- `reuters_1200`

## Noise Injection

The current training script applies noisy training data to view 1:

- clean loaders from `Client_data(...)`
- view-1 loader replaced by `singleview_data_noise(...)`

Control noise behavior in `singlenoise.py` with:

- `sigma`: Gaussian standard deviation
- `noise_ratio`: fraction of samples receiving noise

## Outputs

During/after training:

- console prints communication-round accuracy
- total runtime is printed at the end
- accuracy curve saved to `ACC curve/ACC_curve_<dataset>_noise.pdf`
- plotting scripts can generate additional PDFs (`hwrobust.pdf`, `ps.pdf`)

## Important Notes

- The code uses `.cuda()` directly and sets `CUDA_VISIBLE_DEVICES=0`; a CUDA-enabled environment is assumed.
- If you need CPU-only execution, replace `.cuda()` calls with device-aware code.
- `global_model` is named `gobal_model` in source code (keep this when importing).

## Citation

If you use this code in your research, please cite your related FedRMVL paper/project accordingly.
