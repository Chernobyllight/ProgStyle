# ProgStyle: Image Style Transfer via Progressive Filtering Attention

PyTorch implementation of our paper **ProgStyle: Image Style Transfer via Progressive Filtering Attention** [[Paper](https://arxiv.org/abs/2612.10546)] [[PDF and Supplementary Material](https://arxiv.org/pdf/2612.10546)].

Hongda Liu, Xianke Qiang, Yang Yong, Yiyuan Xie, Yan Liu, Jun Huang, Ruihao Gong

## 📰 I - Introduction

**TL;DR** ProgStyle transfers the appearance of a reference image to a content image by progressively narrowing down which style patches each content patch attends to.

A patch of sky and the edge of a building may need very different strokes from the same painting. Dense attention compares each content patch with every style patch at every round. Selecting just a few matches in the first round, however, can discard useful details too early.

We introduce **Progressive Filtering Attention (PFA)** to refine these matches over successive stylization rounds. PFA combines the current attention scores with those from the previous round, then retains the strongest matches for each content query. Our **Progressive Filtering Transformer (PFT)** uses these matches to guide feature fusion and skips comparisons with discarded style tokens in later rounds.

![ProgStyle framework with the encoder, progressive filtering block, decoder, and attention update](Figs/framework.png)

*Overview of ProgStyle. The lower panel shows how each round updates the attention weights and the mask for the next round.*

![Eight content and style pairs with ProgStyle results and comparisons to ten other methods](Figs/comparison.jpg)

*Visual comparison at 512 × 512 resolution. The first three columns show the content image, the style reference, and our result.*

## 🔧 II - Dependencies

- PyTorch (CUDA), torchvision, PyTorch Lightning
- NumPy, Pillow, tqdm
- scikit-learn and TensorBoard for training

## 🏦 III - Dataset Preparation

For full training, extract [MS COCO train2017](https://cocodataset.org/#download) and [WikiArt](https://www.kaggle.com/competitions/painter-by-numbers/data) into the folders below. The training script uses the five content images and five style images in `TRAIN/test_images/` for validation.

For inference, `TEST/test_images/` includes the example pair from `Figs/`. Replace `c.jpg` and `s.jpg` with your own images to test a different pair. No training datasets are needed for inference.

```text
ProgStyle/
├── datasets/
│   ├── train2017/          # Training content
│   └── wikiart_images/     # Training styles
├── TRAIN/
│   └── test_images/
│       ├── content/        # content_01.jpg … content_05.jpg
│       └── style/          # style_01.jpg … style_05.jpg
└── TEST/
    └── test_images/
        ├── content/
        │   └── c.jpg
        └── style/
            └── s.jpg
```

## 🔒 IV - Pretrained VGG Preparation

Download [pretrained VGG](https://drive.google.com/file/d/13BzdootYTuwCiV4VW0sjSxjopWJiiRZg/view?usp=drive_link) and save it as `vgg_normalised.pth`. Both training and testing initialize the [VGG loss network](LOSS/losses.py).

```text
LOSS/
└── vgg_ckp/
    └── vgg_normalised.pth
```

## 🚅 V - Run

Start each command block from the repository root with the environment active.

### 🏃 V.1 - Train

#### ⚙️ Settings

The `parse_args()` function in [train_ProgStyle.py](TRAIN/train_ProgStyle.py) defines the model and training settings. Use `--ProgStyle-version v1` for independent fusion layers or `--ProgStyle-version v2` to share parameters across rounds as shown in Figure 2. Normal, Plus, and Ultra use `v1`.

To train a specific variant, match its patch size, embedding dimension, encoder depth, and `num_topk` schedule to the [model settings](weights/README.md). Set the schedule as a Python list in `parse_args()`.

#### Try one training step

After downloading VGG, use the bundled images to check the training setup without downloading COCO or WikiArt. This run writes `TRAIN/final_model.ckpt`, replacing any existing file at that path.

```bash
cd TRAIN
python train_ProgStyle.py --gpus 0 --iterations 1 \
  --content ./test_images/content --style ./test_images/style
```

#### Training on one GPU

This example uses the training script’s default architecture.

```bash
cd TRAIN
python train_ProgStyle.py --gpus 0 \
  --content ../datasets/train2017 \
  --style ../datasets/wikiart_images \
  --test-content ./test_images/content \
  --test-style ./test_images/style \
  --log-dir ./
```

For two GPUs, replace `--gpus 0` with `--gpus 0 1`. Training logs are saved in `TRAIN/logs/` and the final checkpoint in `TRAIN/final_model.ckpt`.

### 🚶 V.2 - Test

#### ✅ Checkpoint

Choose a checkpoint and place it at the corresponding path.

| Model | Normal | Plus | Ultra |
| :--- | ---: | ---: | ---: |
| `--ProgStyle-version` | `v1` | `v1` | `v1` |
| `--patch_size` | 16 | 8 | 8 |
| `--embed-dim` | 256 | 256 | 384 |
| `--depth` | 4 | 4 | 4 |
| Checkpoint | `weights/normal/normal.ckpt` | `weights/plus/plus.ckpt` | `weights/ultra/ultra.ckpt` |
| Download | Coming soon | Coming soon | Coming soon |

#### 🖼️ Test on your own images

With `--load-from-pl 1`, [test_image.py](TEST/test_image.py) restores the model settings from the checkpoint, including the full top-k schedule. Choose one of the following commands after entering `TEST/`.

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

By default, the script resizes both inputs to 512 × 512 and processes every content–style pair. Results are saved under `TEST/test_images/output/`. The file `00--01.png` pairs the first content image with the second style image in filename order.

#### 🎨 Test on the example pair

```bash
cd TEST
python test_image.py --load-from-pl 1 --model_ckpt ../weights/normal/normal.ckpt \
  --content-dir ../Figs/content --style-dir ../Figs/style \
  --output-dir ./test_images/output/example
```

Compare `TEST/test_images/output/example/00--00.png` with the example result in `Figs/normal.png`.

#### 🔍 Visualize attention

**1. Enter the visualization directory**

```bash
cd VISUAL
```

**2. Export attention maps for the example pair**

```bash
python generate_attnmap.py --load-from-pl 1 --model_ckpt ../weights/normal/normal.ckpt \
  --content-dir ../Figs/content --style-dir ../Figs/style
```

**3. Save the two PNGs**

```bash
python Visual_atten.py
```

[Visual_atten.py](VISUAL/Visual_atten.py) reads layer 9, head 0, and query 110 by default. It saves the following images in `VISUAL/visualization_results/`.

- `content_query_location_b0_h0_q110.png` marks the selected content patch.
- `style_attention_overlay_b0_h0_q110.png` highlights the corresponding style patches in red.

**To visualize a different image pair**

1. Move any existing `.npy` files out of `VISUAL/results/Attention_map/`.
2. Run `generate_attnmap.py` again with `--content-dir` and `--style-dir` pointing to folders that each contain just one image.
3. In `Visual_atten.py`, set `content_image_path` and `style_image_path` to the **same two image files** used in step 2. Then run `python Visual_atten.py` to save the PNGs.

## ⭐ VI - Citation

If you use ProgStyle in your research, please cite our [paper](https://arxiv.org/abs/2612.10546).

```bibtex
@article{liu2026progstyle,
  title={ProgStyle: Image Style Transfer via Progressive Filtering Attention},
  author={Liu, Hongda and Qiang, Xianke and Yong, Yang and Xie, Yiyuan and Liu, Yan and Huang, Jun and Gong, Ruihao},
  journal={arXiv preprint arXiv:2612.10546},
  year={2026}
}
```

## 🙏 VII - Acknowledgements

We thank the authors of [PFT-SR](https://github.com/CVL-UESTC/PFT-SR) for sharing their code.

## 📧 VIII - Contact

[Hongda Liu](https://github.com/Chernobyllight)
