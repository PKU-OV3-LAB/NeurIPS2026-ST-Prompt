# [NeurIPS2026] Cross-Domain Knowledge Separation and Positive Transmission for Noisy Domain Incremental Learning

<div align="center">
<div>
Kunlun Xu<sup>*</sup>&emsp; Zhengyuan Cai<sup>*</sup>&emsp; Jiahuan Zhou<sup>†</sup>
</div>
<div>Wangxuan Institute of Computer Technology, Peking University</div>
<div><sup>*</sup>Equal contribution &emsp; <sup>†</sup>Corresponding author</div>
</div>

<p align="center">
  <a href="https://zhoujiahuan1991.github.io/pub/NeurIPS2026_Cross-Domain-Knowledge-Separation.pdf">
<img src="https://img.shields.io/badge/Paper-PDF-red" alt="Paper PDF"></a>
  <img src="https://img.shields.io/badge/NeurIPS-2026-blue" alt="NeurIPS 2026">
  <a href="https://github.com/PKU-OV3-LAB/NeurIPS2026-ST-Prompt"><img src="https://hitscounter.dev/api/hit?url=https%3A%2F%2Fgithub.com%2FPKU-OV3-LAB%2FNeurIPS2026-ST-Prompt&amp;label=ST-Prompt&amp;icon=github&amp;color=%233d8bfd" alt="ST-Prompt"></a>
</p>

The *official* repository for **Cross-Domain Knowledge Separation and Positive Transmission for Noisy Domain Incremental Learning** (ST-Prompt).

![Framework](figs/framework.png)

## Installation

```shell
conda create -n stprompt python=3.9
conda activate stprompt
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### Data and Model Preparation

This work primarily utilizes DomainNet, ImageNet-R, and ImageNet-C. You can download DomainNet [here](https://ai.bu.edu/M3SDA/), ImageNet-R [here](https://github.com/hendrycks/imagenet-r), and ImageNet-C [here](https://github.com/hendrycks/robustness). To facilitate your use of our code, we have included the train/test sample split files for each domain of each dataset in `./datasets/image_list/`.

Then your data directory should be organized in the following format (or set `DOMAINNET_ROOT`, `IMAGENET_R_ROOT`, and `IMAGENET_C_ROOT`):

- **./data**
  - *domainnet*
  - *imagenet-r*
  - *imagenet-c*

The pre-trained model weights (`vit_base_patch16_224.augreg_in21k`) can be downloaded from [here](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k) and are loaded automatically by `timm`.

### ST-Prompt

You can directly run the pre-written shell script:

```shell
sh scripts/DomainNet.sh
sh scripts/ImageNet-R.sh
sh scripts/ImageNet-C.sh
```

If you want to run all 9 experiments across the three datasets in one go, you can run:

```shell
sh scripts/all_datasets.sh
```

## Results
The following results were obtained with a single NVIDIA 4090 GPU:

![Results](figs/results.jpg)

## Citation

If you find our paper and code useful, please cite:

```bibtex
@inproceedings{xucross,
  title={Cross-Domain Knowledge Separation and Positive Transmission for Noisy Domain Incremental Learning},
  author={Xu, Kunlun and Cai, Zhengyuan and Zhou, Jiahuan},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems}
}
```

## Acknowledgement

Our code is based on the PyTorch implementation of [KA-Prompt](https://github.com/PKU-OV3-LAB/ICML2025-KA-Prompt).

## Contact

For questions, please contact Kunlun Xu (xkl@stu.pku.edu.cn).

Welcome to our Laboratory Homepage ([OV<sup>3</sup> Lab](https://zhoujiahuan1991.github.io/)) for more information about our papers, source codes, and datasets.
