# Grading Knee Osteoarthritis Severity from X-rays: Fine-Tuned ResNet-18 vs. Logistic Regression

**Team:** Steven Sanchez-Deleg (solo) · **Track:** Images · CSCI 357 final project, December 2026

**Result in one sentence:** _TODO after the run, e.g. "The fine-tuned ResNet-18 reached X% test accuracy (macro-F1 Y) vs. Z% (macro-F1 W) for logistic regression on raw pixels, with most remaining errors between neighbouring KL grades."_

**Video:** _TODO: link (YouTube unlisted or Google Drive)_

## What this project does
Predicts the Kellgren-Lawrence (KL) osteoarthritis grade (0 = healthy to 4 = severe) from a single knee X-ray, and tests whether a pretrained CNN earns its keep over a first-half baseline on the same held-out test set.

- **Baseline:** multinomial logistic regression (scikit-learn) on 64x64 grayscale pixels, flattened and standardized, `class_weight="balanced"`, L2 strength chosen on the validation set.
- **Network:** ResNet-18 pretrained on ImageNet (torchvision `ResNet18_Weights.IMAGENET1K_V1`), final layer replaced by a 5-class head, fully fine-tuned at 128x128 with Adam. Trained twice: run A without regularization, then run B with data augmentation, weight decay and early stopping on validation loss. The run with the better validation macro-F1 is kept.
- **Split:** the dataset's own `train` / `val` / `test` folders (5,778 / 826 / 1,656 images), made once. All choices use validation; the test set is used once at the end for both models. Fixed seed `42`.

## Data
[Knee Osteoarthritis Dataset with Severity Grading](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity) (Kaggle, `shashwatwork/knee-osteoarthritis-dataset-with-severity`), originally from Chen, P. (2018), Mendeley Data, [doi:10.17632/56rmx5bjcr.1](https://data.mendeley.com/datasets/56rmx5bjcr). 8,260 de-identified grayscale knee crops. The data is not in this repo.

## How to run (Kaggle, recommended)
1. Go to kaggle.com, click **Create > New Notebook**, then **File > Import Notebook** and upload `knee_oa_kl_grading.ipynb`.
2. In the right panel, **Add Input** and search for `knee-osteoarthritis-dataset-with-severity` (by shashwatwork). Add it. The notebook finds the folder automatically.
3. **Settings > Accelerator > GPU T4 x2** (or P100). **Settings > Internet > On** (needed once to download the ResNet-18 weights; requires a phone-verified Kaggle account).
4. **Run All.** Everything is written to `/kaggle/working/outputs/`: figures (`figures/*.png`), `test_results.csv` / `.md`, training histories, `summary.json` and the trained weights `resnet18_kl_best.pt`. Download them from the Output panel.

To check the pipeline quickly first, add a cell at the very top with `import os; os.environ["QUICK"] = "1"`, run all (about 2 minutes, a few images per class), then remove that cell, restart and run all for real.

## How to run elsewhere (Colab or a local machine)
```bash
pip install -r requirements.txt
# Kaggle API token needed for kagglehub: https://www.kaggle.com/settings -> Create New Token
jupyter notebook knee_oa_kl_grading.ipynb   # then Run All
```
Off Kaggle, the notebook downloads the dataset with `kagglehub`. Or set `DATA_DIR=/path/to/folder/with/train_val_test` before starting.

## Runtime and hardware
_TODO after the run: fill in from the notebook output._ Expected on a Kaggle T4 GPU: loading and EDA about 1 min, logistic regression about 1-3 min on CPU (3 values of C), ResNet-18 about 10-20 s per epoch, roughly 10-15 min for both runs. Trained weights are about 45 MB.

## Notebook contents
1. Setup (config, seed, device)
2. Data indexing from the dataset's folders, plus an exact-duplicate leakage check across splits
3. Image loading (64x64 for the baseline, 128x128 for the network)
4. EDA: counts per grade and split, 5 example X-rays per grade, mean image per grade, intensity histograms by grade
5. Baseline: logistic regression with C chosen on validation, and its weight maps
6. Network: one-batch overfit sanity check, run A and run B, loss/accuracy curves, model choice on validation
7. Test-set comparison table (accuracy, balanced accuracy, macro/weighted F1, quadratic weighted kappa, within-one-grade accuracy, training time, parameters), classification reports, confusion matrices, per-grade F1 bars
8. Error analysis: off-by-one vs. bigger errors, most-confident mistakes for each model, cases the network fixes
9. Live demo: `grade_xray(path)` on a new X-ray not in the dataset
10. Summary

## References
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
- Kellgren, J. H. & Lawrence, J. S. (1957). Radiological assessment of osteo-arthrosis. Ann. Rheum. Dis.
- PyTorch transfer learning tutorial: https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
- _TODO: any Kaggle notebook or blog post you read for ideas._

## Responsible use
The images are public and de-identified. This is a course project, not a diagnostic tool, and its predictions are not medical advice.
