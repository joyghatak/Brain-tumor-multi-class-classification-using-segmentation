# Brain Tumour Multiclass Classification Using Segmentation

**A notebook-oriented PyTorch research workflow for four-class brain MRI classification, proxy-mask segmentation, Grad-CAM, uncertainty estimation, and test-time augmentation.**

> **Research and educational use only.** This project is not a medical device and must not be used to diagnose, triage, or guide treatment. Its segmentation masks are generated using image-processing heuristics rather than radiologist-verified annotations. All outputs require independent expert interpretation.

## Repository status

**Important:** At the time of this audit, the repository contains only a `README.md` file. The notebook, Python source files, checkpoints, dependency manifest, figures, and report artefacts described in earlier documentation are not present in the current Git tree.

This README therefore documents the implementation claims recorded in the existing project description, but it cannot provide a verified installation or execution procedure until the implementation is committed.

## Intended research workflow (as described in the existing project documentation)

The previous documentation describes a PyTorch pipeline for four brain MRI image classes:

- Glioma
- Meningioma
- No Tumor
- Pituitary

It describes two classifier experiments:

1. A full-image EfficientNet-B0-based classifier.
2. An ROI-guided classifier using an Attention U-Net-derived region of interest.

The documented auxiliary methods include Grad-CAM, Monte Carlo Dropout, test-time augmentation, and PDF/JSON report generation.

These are descriptions from the repository's prior README, not independently verified live code in the current repository tree.

## Documented architecture (not verified against committed source)

```text
Brain MRI image
      |
      v
Brain contour crop and resize
      |
      +-------------------------------+
      |                               |
      v                               v
Full-image EfficientNet-B0       Attention U-Net
      |                               |
      v                               v
Four-class probabilities        Heuristic proxy-mask
                                      |
                                      v
                                ROI extraction
                                      |
                                      v
                              ROI classifier
      |                               |
      +---------------+---------------+
                      |
                      v
        Grad-CAM / MC Dropout / TTA
                      |
                      v
             Prediction visualisation
                      |
                      v
              PDF / JSON report
```

## Previously documented experiment values

The previous README reported the following results:

| Metric | Standard classifier | ROI-guided classifier |
|---|---:|---:|
| Test accuracy | 93.69% | 94.77% |
| Macro F1 | 93.83% | 94.86% |

It also reported a best validation Dice of 0.8554 and validation IoU of 0.7498 for a segmenter trained against proxy masks.

**These values are historical documentation claims only.** The corresponding metrics files, checkpoints, notebook, and evaluation outputs are absent from the current repository tree, so they cannot be verified in this audit. They should not be treated as reproducible results until the exact experiment artefacts and evaluation protocol are committed.

## Critical methodology limitation: proxy masks

The prior documentation states that the segmentation masks were generated from CLAHE, Otsu thresholding, morphological cleanup, and largest-component extraction because the dataset did not contain ground-truth tumour masks.

Consequently, segmentation Dice/IoU against these proxy masks measure agreement with a heuristic target, not segmentation accuracy against radiologist-annotated tumour boundaries. A segmentation model trained this way should not be described as clinically validated tumour segmentation.

## Dataset

The previous README identifies BRISC2025 and a KaggleHub download workflow. The dataset files and notebook are not currently present in this repository, and no executable data loader can be inspected here.

Before reuse, obtain the dataset from its original provider and follow its licence, attribution, and citation requirements.

## Installation and execution

A verified setup procedure cannot currently be supplied because the repository does not contain:

- A notebook or Python entry point.
- A `requirements.txt` or environment lockfile.
- Model checkpoints.
- Dataset download/preparation code.
- A runnable Streamlit application.

Once these files are committed, add the exact tested Python/PyTorch versions and a reproducible command sequence. Do not rely on the old README's package installation command as a verified setup for the current repository state.

## Screenshots and results

No image files, screenshots, plots, or reports are present in the current repository tree. Add actual outputs under a directory such as `docs/images/` only after restoring the implementation and generating them from a documented run.

## Limitations

- The implementation is absent from the current repository tree, so functionality cannot be independently confirmed.
- Previously documented segmentation targets are heuristic proxy masks, not radiologist-verified annotations.
- ROI classification depends on the quality of the proxy segmentation and ROI fallback logic.
- The prior documentation itself noted overfitting risk in the ROI-guided pipeline.
- No current source or evaluation artefacts are available to reproduce the reported classification or segmentation results.
- Grad-CAM visualisations show model-associated activation patterns; they do not establish causal reasoning.
- MC Dropout and TTA outputs do not establish calibrated clinical uncertainty.
- Performance on external hospitals, scanners, acquisition protocols, and patient populations is not established.

## Restoration checklist

Before presenting this repository as a runnable project, commit:

1. The research notebook or source implementation.
2. A dependency manifest with tested versions.
3. A dataset acquisition and preparation guide.
4. Model checkpoints or explicit instructions for obtaining them.
5. Evaluation JSON/CSV files and the exact split protocol.
6. Genuine visual outputs and interface screenshots, if a UI exists.
7. A licence compatible with the source code and all redistributed artefacts.

## License

No top-level `LICENSE` file is present in the current repository tree. Confirm the rights to the code, model files, and dataset before selecting a licence.
