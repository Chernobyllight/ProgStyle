# ProgStyle checkpoints

## 1. Model overview

| Model | Path from the repository root | Patch size | Embedding dimension | Encoder depth | Fusion layers |
| --- | --- | ---: | ---: | ---: | ---: |
| Normal | `weights/normal/normal.ckpt` | 16 | 256 | 4 | 10 |
| Plus | `weights/plus/plus.ckpt` | 8 | 256 | 4 | 14 |
| Ultra | `weights/ultra/ultra.ckpt` | 8 | 384 | 4 | 14 |

## 2. Automatic inference

`--load-from-pl 1` restores all model settings, including `num_topk`, from the checkpoint.

Save your checkpoint at the path above and [download VGG](../LOSS/vgg_ckp/readme.md) to `LOSS/vgg_ckp/vgg_normalised.pth`. Use the included pair or replace the images in `TEST/test_images/content/` and `TEST/test_images/style/`. From the repository root, run the command for your model.

```bash
cd TEST

# Normal
python test_image.py --load-from-pl 1 --model_ckpt ../weights/normal/normal.ckpt \
  --output-dir ./test_images/output/normal

# Plus
python test_image.py --load-from-pl 1 --model_ckpt ../weights/plus/plus.ckpt \
  --output-dir ./test_images/output/plus

# Ultra
python test_image.py --load-from-pl 1 --model_ckpt ../weights/ultra/ultra.ckpt \
  --output-dir ./test_images/output/ultra
```

## 3. Manual inference

With `--load-from-pl 0`, use the settings for your checkpoint and keep all other architecture defaults.

| Argument | Normal | Plus | Ultra |
| --- | ---: | ---: | ---: |
| `--ProgStyle-version` | `v1` | `v1` | `v1` |
| `--patch_size` | 16 | 8 | 8 |
| `--embed-dim` | 256 | 256 | 384 |
| `--depth` | 4 | 4 | 4 |

In [test_image.py](../TEST/test_image.py), use **only the list for your model** as the `--num-topk` default in `parse_args()`.

**Normal**

```python
num_topk = [256, 256, 128, 128, 64, 64, 32, 32, 16, 16]
```

**Plus or Ultra**

```python
num_topk = [1024, 1024, 512, 512, 256, 256, 128, 128, 64, 64, 32, 32, 16, 16]
```
