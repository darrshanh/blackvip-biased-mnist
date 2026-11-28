# BlackVIP on Colour-Biased MNIST

A compact reproduction of **BlackVIP: Black-Box Visual Prompting for Robust Transfer Learning** (Oh et al., CVPR 2023) for a Deep Neural Networks course assignment.

A frozen CLIP ViT-B/16 is used as a black box: only its output scores are read, and no gradients flow through it. A small **Coordinator** network generates an image-specific visual prompt that is added to each input image. The Coordinator is trained with zeroth-order optimisation (**SPSA** and **SPSA-GC**) on a 16-shot Colour-Biased MNIST task.

The results below come from one self-contained notebook: [blackvip_biased_mnist_fp32.ipynb](blackvip_biased_mnist_fp32.ipynb). [blackvip_biased_mnist.ipynb](blackvip_biased_mnist.ipynb) is an earlier, shorter half-precision version, kept for reference.

## Method

- **Black box:** CLIP ViT-B/16 zero-shot classifier with text prompts "This is a photo of {digit}". All of its parameters are frozen.
- **Coordinator:** a frozen MAE ViT-B/16 encoder gives a 768-d image feature. It is joined with a learnable 800-d prompt trigger, reshaped to 32×7×7 and decoded by a light transposed-convolution decoder into a 3×224×224 prompt. Only the decoder and trigger are trained (9,920 parameters).
- **Prompting:** the prompted image is `clip(x + ε·prompt)`, clipped to CLIP's valid pixel range.
- **SPSA:** each step perturbs all Coordinator parameters at once and queries the black box at `w + c_k·Δ` and `w − c_k·Δ`. The gradient is estimated from the loss difference, averaged over 5 perturbations (10 queries per step).
- **SPSA-GC:** adds a momentum look-ahead correction to the SPSA estimate: `m_k = β·m_{k−1} + ĝ_k`, then `w ← w − a_k(ĝ_k + β·m_k)`.

## Setup

- **Task:** 10-class digit recognition. In training, the background colour matches the digit 80% of the time (ρ = 0.8); in the 10,000-image test set only 20% of the time (ρ = 0.2).
- **Training data:** 16 images per class (160 images, the official repository's seed-1 split), batch size 32.
- **Hyper-parameters:** from the official repository's Biased MNIST setting: a = 0.01, c = 0.01, α = 0.4, γ = 0.1, β = 0.9, ε = 1.0.
- **Schedule:** 1,000 epochs (5,000 steps) per method. The paper's setting is 5,000 epochs, so this is a shortened reproduction.
- **Precision:** full precision (fp32).
- **Fair comparison:** both methods start from the same Coordinator weights and use the same data order and perturbations.

## Results

Test accuracy on the full 10,000-image test set (ρ = 0.2):

| Method | Test accuracy |
|---|---|
| Zero-shot CLIP (no prompt) | 37.56% |
| CLIP + untrained Coordinator | 39.73% |
| BlackVIP, SPSA (1,000 epochs) | 54.67% |
| BlackVIP, SPSA-GC (1,000 epochs) | **64.15%** |

Using only the black box's output scores, BlackVIP improves the frozen model by about 26.6 points. SPSA-GC learns faster and reaches a higher accuracy than plain SPSA under the same budget, as the paper reports.

The notebook also shows the training loss and accuracy curves, the generated prompts across training, per-class accuracy and confusion matrices.

## Notes

- **Full precision.** The official code runs the black box in half precision (fp16). With these hyper-parameters, the loss difference between the two perturbed queries is about 10⁻³, close to fp16's rounding error on CLIP's output scores, which adds noise to the gradient estimate. This notebook therefore uses fp32, at a higher cost per query.
- This is a shortened reproduction: 1,000 epochs instead of the paper's 5,000, with a single seed.

## How to run

1. Install PyTorch for your CUDA version from pytorch.org, then install the other requirements:
   ```
   pip install -r requirements.txt
   ```
2. Generate the dataset (downloads MNIST into `data/`):
   ```
   python data_prep/prepare_data.py --data-root data
   ```
   The generator assigns colours randomly without a fixed seed, so regenerated images may be coloured differently from ours. The 16-shot split (`data_prep/train_16shot_seed1.json`) lists the image files used for training.
3. Run the notebook from the repository root (or open it in Jupyter / VS Code and run all cells):
   ```
   jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 blackvip_biased_mnist_fp32.ipynb
   ```
   Pretrained CLIP and MAE weights download automatically on the first run. Every run trains from scratch and saves its log, history and final weights to a new `output/fp32_run_<date>_<time>/` folder.

On an RTX 4060 Laptop GPU (8 GB), the full run takes about 7 hours. Training time is capped at 3.5 hours per method, so slower hardware stops before 1,000 epochs.

## Credits

- Method and reference implementation: [BlackVIP](https://github.com/changdaeoh/BlackVIP) by Changdae Oh et al. (CVPR 2023). The Coordinator, prompting and SPSA/SPSA-GC code in the notebook is adapted from `trainers/visual_prompters.py` and `trainers/blackvip.py` of that repository. The notebook computes the frozen MAE features once per image rather than on every query; this gives the same values and halves the compute.
- `clip/`: OpenAI CLIP (MIT license), as vendored in the BlackVIP repository.
- `data_prep/colour_biased_mnist.py`: Biased-MNIST from [ReBias](https://github.com/clovaai/rebias) (NAVER Corp., MIT license), as used in the BlackVIP repository.
