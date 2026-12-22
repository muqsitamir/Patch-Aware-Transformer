# Urban Elements ReID Challenge 2026

Our entry to the [Urban Elements ReID Challenge](http://www-vpu.eps.uam.es/challenges/UrbanReIDChallenge2026/) at ICIP 2026
([Kaggle page](https://www.kaggle.com/competitions/urban-elements-re-id-challenge-2026/)). Given a photo of a bin, a
container, a crossing or a traffic sign, the task is to find the same object in photos taken at another time or by another
camera. Two signs of the same type are built to look identical, so this is harder than telling object types apart.

The code builds on [Part-Aware Transformer](https://github.com/liyuke65535/Part-Aware-Transformer) (PAT, ICCV 2023), the
baseline given by the organisers.

## What worked

The biggest gains came from simple choices, which improved our leaderboard mAP by about 5% relative.

- **Keep the shape of each crop.** PAT was made for people and squeezes every image into 256×128. Signs, bins and crossings
  have very different shapes, so we resize each crop to fit inside 288×256 and pad the rest with grey.
- **A larger backbone.** ViT-L/16 in place of ViT-B/16.
- **Colours of the target camera.** In the last training stage, training crops are recoloured with the colour statistics of
  the unlabelled query images.
- **Re-ranking.** Matches are re-ranked with k-reciprocal neighbours at test time.

## What we tried and left out

None of these is in the final submission.

| Idea | Where |
|---|---|
| Object class as an extra training loss, and as a penalty between classes at retrieval | `main`, [`utils/class_aware.py`](utils/class_aware.py) |
| Averaging the features of two models | `main`, [`fuse_features.py`](fuse_features.py) |
| Choosing image patches by object class | [`class-guided-token`](https://github.com/muqsitamir/Patch-Aware-Transformer/tree/class-guided-token) |
| Test-time augmentation, re-ranking within a class, DINOv2 features | [`external-data`](https://github.com/muqsitamir/Patch-Aware-Transformer/tree/external-data) |
| Masking the background and steering attention to the object | [`fresh-start`](https://github.com/muqsitamir/Patch-Aware-Transformer/tree/fresh-start) |

## Run the final model

The final code is on the branch
[`best-baseline-4322bfc`](https://github.com/muqsitamir/Patch-Aware-Transformer/tree/best-baseline-4322bfc).

```bash
git clone -b best-baseline-4322bfc https://github.com/muqsitamir/Patch-Aware-Transformer.git
cd Patch-Aware-Transformer
conda create -n pat python=3.10
conda activate pat
pip install -r requirements.txt
```

You need the challenge data from Kaggle and the ImageNet weights `jx_vit_large_p16_224-4ee7a4dc.pth`.

```bash
export CHALLENGE_ROOT=/path/to/Urban2026
export PRETRAIN_DIR=/path/to/pretrained

# last training stage, starting from a ViT-L model already trained on the task
export BASE_CKPT=/path/to/base_checkpoint.pth
bash scripts/reproduce_urban2026_final.sh

# Kaggle file from a trained model
export CHECKPOINT=/path/to/part_attention_vit_8.pth
bash scripts/export_urban2026_final.sh
```

The Kaggle file is written to `submissions/final_submission.csv`.

## Credits

By Muqsit Islam and Oliver Millinge. Oliver wrote the background masking on `fresh-start`.

The model and most of the training code come from PAT, which itself builds on
[TransReID](https://github.com/damo-cv/TransReID). To train PAT on person datasets, follow the
[original README](https://github.com/liyuke65535/Part-Aware-Transformer#readme). If you use the model, please cite its authors:

```bibtex
@inproceedings{ni2023part,
  title={Part-Aware Transformer for Generalizable Person Re-identification},
  author={Ni, Hao and Li, Yuke and Gao, Lianli and Shen, Heng Tao and Song, Jingkuan},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={11280--11289},
  year={2023}
}
```
