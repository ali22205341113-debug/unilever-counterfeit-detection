# Explainable Deep Learning-Based Counterfeit Detection for Unilever FMCG Packaging

## 1. Abstract
Counterfeit Fast-Moving Consumer Goods (FMCG) pose severe health, economic, and brand-trust risks. This study presents an end-to-end, explainable counterfeit detection pipeline for four Unilever product lines (**Dove**, **Close Up**, **Ponds**, and **Pepsodent**) using a `timm` pre-trained **ResNet50** classifier, **Genuine Feature Prototype Cosine Similarity**, and **Grad-CAM** visual explanations. Across a stratified dataset of **481 images** (422 genuine, 59 counterfeit) split 70/15/15 into train (336), validation (72), and test (73) sets, weighted cross-entropy training achieves **1.0000** accuracy, macro F1, counterfeit F1, and ROC-AUC on the test set, with mean prototype cosine similarity of **0.7559** for genuine samples versus **0.2394** for counterfeit samples.

## 2. Dataset & Preprocessing
- **Total Clean Dataset:** 481 images (422 genuine, 59 counterfeit) across *Dove*, *Close Up*, *Ponds*, and *Pepsodent*.
- **Stratified Split (`splits_manifest.csv`):**
  - **Train:** 336 images (295 genuine, 41 counterfeit)
  - **Validation:** 72 images (63 genuine, 9 counterfeit)
  - **Test:** 73 images (64 genuine, 9 counterfeit)
- **Data Hygiene:** Extraneous/synthetic data folders (`synthetic_fake` and non-split/non-raw folders) were separated from the core evaluation pipeline to prevent data leakage or distribution distortion.

## 3. Methodology
- **Backbone & Loss Function:** Pre-trained `resnet50` initialized via `timm` and trained for 12 epochs using **Weighted Cross-Entropy Loss** (`[1.756, 0.244]` for `[counterfeit, genuine]`) to address class imbalance.
- **Similarity & Prototype Verification:** L2-normalized feature embeddings from the genuine training set form a genuine prototype vector; test samples are scored via both `proto_cosine_sim` and `max_genuine_cosine_sim`.
- **Explainability (Grad-CAM):** Class activation maps extracted from `layer4[-1]` generate `Original | Heatmap | Overlay` panels in `outputs/gradcam` to highlight discriminative packaging regions.

## 4. Experimental Results & Brand-Wise Analysis
On the unseen 73-image test set, the model achieved **Accuracy = 1.0000**, **Precision = 1.0000**, **Recall = 1.0000**, **F1 = 1.0000**, **ROC-AUC = 1.0000**, and Confusion Matrix `[[9, 0], [0, 64]]`.

| Brand | True Class | Count | Accuracy | Avg Fake Prob | Avg Proto CosineSim | Avg Max CosineSim |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `close_up` | `genuine` | 16 | 1.0000 | 0.0008 | 0.7909 | 0.8399 |
| `dove` | `counterfeit` | 9 | 1.0000 | 0.9986 | 0.2394 | 0.4044 |
| `dove` | `genuine` | 11 | 1.0000 | 0.0013 | 0.7099 | 0.8256 |
| `pepsodent` | `genuine` | 27 | 1.0000 | 0.0013 | 0.7641 | 0.8385 |
| `ponds` | `genuine` | 10 | 1.0000 | 0.0021 | 0.7282 | 0.7954 |

## 5. Limitations & Future Work
- **Counterfeit Brand Coverage:** In the current 481-image split, test counterfeit samples are concentrated in `dove` (`n = 9`), while overall counterfeit samples (`59`) are fewer than genuine samples (`422`). Expanding counterfeit samples across *Close Up*, *Ponds*, and *Pepsodent* is recommended.
- **Real-World Domain Shift:** Evaluating newly captured images under varied lighting, angles, and backgrounds via `predict_single.py` and reviewing Grad-CAM overlays ensures predictions rely on packaging details rather than capture conditions.

## 6. Conclusion
Combining weighted `resnet50` classification, genuine prototype cosine similarity, and Grad-CAM visualization provides both high discriminative accuracy and transparent visual verification for Unilever counterfeit screening.
