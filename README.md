# Knee Osteoarthritis Grading from X-rays

**Can a fine-tuned CNN grade arthritis severity better than a pixel-level baseline, and where does it still go wrong?**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-baseline-F7931E?logo=scikitlearn&logoColor=white)
![Kaggle](https://img.shields.io/badge/Runs%20on-Kaggle%20GPU-20BEFF?logo=kaggle&logoColor=white)

Steven Sanchez-Deleg · CSCI 357 final project (Images track), December 2026 · 🎥 **[Video walkthrough](https://drive.google.com/file/d/1HIY5M4CipnfP-JdoGJgS20zFlqCdEnvt/view?usp=sharing)** · 📄 **[Full report (PDF)](REPORT.pdf)** · 📓 **[Live notebook on Kaggle](https://www.kaggle.com/code/stevensanchezdeleg/knee-osteoarthritis-discoveries)**

> **Result:** An ImageNet-pretrained ResNet-18, fine-tuned on 5,778 knee X-rays, grades osteoarthritis severity (Kellgren-Lawrence 0-4) with **65.4% test accuracy and 0.80 quadratic weighted kappa**, versus **41.2% and 0.49** for logistic regression on raw pixels. 91.5% of its predictions are within one grade of the expert label.

![Confusion matrices for both models on the 1,656-image test set](figures/test_confusion_matrices.png)

## Why this project
Doctors grade knee osteoarthritis on the 5-level Kellgren-Lawrence (KL) scale by reading X-rays. The work is slow, and readers often disagree on the middle grades. A consistent automatic grader could help track how the disease progresses. Most public notebooks on this dataset report only CNN accuracy. This project asks a harder question: **how much does deep learning actually add over a simple baseline, and which mistakes remain?**

## Results (test set, 1,656 X-rays, used once)

| Model | Accuracy | Balanced acc. | Macro-F1 | Quadratic kappa | Within 1 grade | Train time | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression (64x64 pixels, C = 0.01) | 0.412 | 0.451 | 0.404 | 0.485 | 0.792 | 107 s (CPU) | 20 K |
| **ResNet-18, fine-tuned (128x128)** | **0.654** | **0.657** | **0.662** | **0.796** | **0.915** | 97 s (GPU) | 11.2 M |

<p align="center"><img src="figures/test_per_class_f1.png" width="640" alt="Per-grade F1 for both models"></p>

**Key findings**
- **The network earned its keep.** It added 24 accuracy points and 0.26 macro-F1, and it more than halved the large errors: 141 predictions off by two or more grades, against 345 for the baseline. On a Kaggle GPU it trained in about the same wall time as the baseline took on CPU.
- **Regularization mattered more than any other choice.** Fine-tuning without it (run A) overfit within 2 epochs: training accuracy reached 97%, and validation loss doubled from 1.04 to 2.02. Adding augmentation, weight decay and early stopping (run B) raised validation macro-F1 from 0.52 to 0.61.
- **The hard part is KL1 ("doubtful").** Both models do worst on this grade (F1 0.24 and 0.30), and the network sends 54% of true KL1 knees to KL0. Radiologists struggle with the same boundary, since KL1 is defined by *possible* osteophytes.
- **The baseline learns brightness rather than anatomy.** Its most confident mistakes are dark, low-contrast healthy knees called "severe", and a knee with surgical screws called "healthy". The network's mistakes are mostly off by one grade (75% of its errors).

<p align="center"><img src="figures/nn_training_curves.png" width="760" alt="Training and validation curves for the two fine-tuning runs"></p>

## Approach
| | Baseline | Network |
|---|---|---|
| Model | Multinomial logistic regression (scikit-learn), `class_weight="balanced"` | ResNet-18 pretrained on ImageNet (torchvision `IMAGENET1K_V1`), new 5-class head, all layers fine-tuned with Adam (lr 1e-4) |
| Input | 64x64 grayscale, flattened to 4,096 standardized features | 128x128 grayscale copied to 3 channels, ImageNet-normalized |
| Regularization | L2 strength chosen on validation (C in {1e-4, 1e-3, 1e-2}) | Flips, ±10° rotation, shift/zoom, brightness/contrast jitter; weight decay 1e-4; LR halved on plateau; early stopping (patience 5) |

- **Data:** [Knee Osteoarthritis Dataset with Severity Grading](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity) (Kaggle), originally Chen, P. (2018), Mendeley Data, [doi:10.17632/56rmx5bjcr.1](https://data.mendeley.com/datasets/56rmx5bjcr). 8,260 de-identified 224x224 knee-joint crops. Classes are imbalanced: KL4 is about 3% of images.
- **Split:** the dataset's own `train` / `val` / `test` folders (5,778 / 826 / 1,656). An MD5 check found no duplicate images across splits. Every decision (C, epochs, which run to keep) was made on validation, and the test set was scored once, at the end, for both models. Fixed seed 42.
- **Metrics:** with imbalanced, ordered classes, accuracy alone misleads. The table adds balanced accuracy, macro-F1, quadratic weighted kappa (the standard agreement score for KL grading), and within-one-grade accuracy.

<details>
<summary><b>More figures: EDA and error analysis</b></summary>

| | |
|---|---|
| ![Five X-rays per grade](figures/eda_grid_per_grade.png) | ![Counts per grade and split](figures/eda_counts_per_split.png) |
| ![Mean image and intensity histograms](figures/eda_mean_image_and_intensity.png) | ![Baseline weight maps](figures/baseline_weight_maps.png) |
| ![Network's most confident mistakes](figures/errors_network.png) | ![Baseline's most confident mistakes](figures/errors_baseline.png) |
| ![Network right, baseline wrong](figures/examples_network_right_baseline_wrong.png) | ![Demo prediction](figures/demo_9809967_2.png) |

</details>

## Run it yourself
**On Kaggle (recommended, free GPU):**
1. On kaggle.com, click **Create > New Notebook**, then **File > Import Notebook** and upload `knee_oa_kl_grading.ipynb`.
2. Click **Add Input** and add `knee-osteoarthritis-dataset-with-severity` (by shashwatwork). The notebook finds it automatically.
3. Under **Settings**, set **Accelerator** to a GPU and turn **Internet** on. Internet is needed once, to download the ResNet-18 weights, and Kaggle requires a phone-verified account for it.
4. Click **Run All**. Figures, metrics, training histories and the trained weights (`resnet18_kl_best.pt`, about 45 MB) are written to `/kaggle/working/outputs/`.

For a quick smoke test first, add `import os; os.environ["QUICK"] = "1"` as the first cell (a few images per class, 2 epochs).

**Elsewhere (Colab or local):** run `pip install -r requirements.txt`, set up a [Kaggle API token](https://www.kaggle.com/settings) for `kagglehub`, then open the notebook and click Run All. Off Kaggle, the notebook downloads the dataset itself. You can also set `DATA_DIR` to a local copy.

**Runtime (measured on a Kaggle GPU):** logistic regression took 107 s to fit for the chosen C (about 4 minutes for the full 3-value search, on CPU). ResNet-18 took 4 s per epoch without augmentation and 6 s with it: 46 s for run A (12 epochs) and 97 s for run B (16 epochs, stopped early). The whole notebook should finish in roughly 10-15 minutes, most of it the baseline search and image loading.

## Repository layout
```
knee_oa_kl_grading.ipynb   end-to-end notebook: data prep, EDA, baseline + network
                           training, evaluation, every figure and table, live demo
REPORT.pdf                 the written report
figures/                   every figure in this README and the report (produced by the notebook)
results/                   test metrics, training histories, C search, error profile (CSV/JSON)
requirements.txt
```

## Limitations and next steps
- A single fixed split and one seed, so there are no confidence intervals. Repeated seeds or a bootstrap over the test set would show how stable the 24-point gap is.
- The labels are ordinal, but both models treat them as unrelated classes. An ordinal loss, or regression on the grade, could reduce off-by-two errors.
- Higher resolution (224x224) or a larger backbone could help with the subtle KL1 osteophytes. So could test-time augmentation, or Grad-CAM to check that the network looks at the joint space.
- The model has only been tested on images from this dataset's source. X-rays from other hospitals would need external validation.

## Responsible use
The images are public and de-identified. This is a course project, **not a diagnostic tool**, and its predictions are not medical advice. The pretrained weights come from ImageNet (natural photos, not radiographs), and rare grades such as KL4 have few training examples. Per-grade performance should therefore be checked before trusting any single prediction.

## References
- He, K., Zhang, X., Ren, S. & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Kellgren, J. H. & Lawrence, J. S. (1957). Radiological assessment of osteo-arthrosis. *Annals of the Rheumatic Diseases*.
- Chen, P. (2018). Knee Osteoarthritis Severity Grading Dataset. *Mendeley Data*, v1.
- PyTorch transfer-learning tutorial: https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
