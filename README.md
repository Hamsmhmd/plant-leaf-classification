# 🌿 Apple Leaf Health Classification

Binary image classification of apple leaves (**healthy** vs **diseased**) using a fully connected NN, a CNN trained from scratch, and transfer learning with MobileNetV2.

Built as a deep learning course project and run on Google Colab (T4 GPU).

## Dataset

[Plant Pathology 2021 – FGVC8](https://www.kaggle.com/competitions/plant-pathology-2021-fgvc8) (Kaggle), about 18.6K apple leaf images.

The original labels are multi-label (several diseases can appear on the same leaf), so they were converted to binary:
- `healthy` → 0
- any disease → 1

The dataset is **not included** in this repository. Download it from Kaggle (you need to join the competition first).

## Pipeline

1. **Data understanding**: label distribution, image sizes, sample images.
2. **Problems found and how they were handled:**
   - Multi-label annotations → converted to binary.
   - Class imbalance (about 75% diseased) → class weights, and evaluation with precision / recall / F1 / AUC instead of accuracy alone.
   - Very large images → resized to 224×224.
   - Duplicate images → detected with an MD5 hash and removed **before** splitting, to avoid data leakage.
   - No labeled test set (the competition test set is hidden) → own split.
3. **Split** (stratified): 70% train (13,023) / 15% validation (2,791) / 15% test (2,791).
4. **Data augmentation**: random flip, rotation, zoom, contrast and brightness, applied during training only.
5. **Models**:
   - NN (MLP) on downsized images
   - CNN from scratch (4 conv blocks with BatchNorm)
   - MobileNetV2 (ImageNet weights): feature extraction, then fine-tuning of the last 30 layers

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| NN | 0.7255 | 0.8346 | 0.7916 | 0.8125 | 0.7541 |
| CNN | 0.9437 | 0.9924 | 0.9323 | 0.9614 | 0.9911 |
| MobileNetV2 (Transfer) | **0.9552** | 0.9872 | **0.9528** | **0.9697** | **0.9915** |

Precision, recall and F1 are for the "diseased" class. AUC is computed for the model as a whole.

The NN performs worst because it flattens the image and loses the spatial relationship between pixels. The CNN and MobileNetV2 are close; MobileNetV2 is slightly better, mainly on recall.

## How to run

1. Open `plant_leaf_health_classification.ipynb` in Google Colab.
2. Set the runtime to **T4 GPU** (Runtime → Change runtime type).
3. Join the competition on Kaggle and create an API key (Settings → API).
4. Run the cells in order. The notebook asks you to upload your own `kaggle.json`, then downloads the data.

## Limitations

- Only apple leaves, so results may not transfer to other plants.
- Images are resized to a square, which distorts the aspect ratio and loses fine detail.
- The hash only catches identical duplicates, not near-duplicates.
- Some errors come from mild symptoms or difficult lighting.

## Tech

Python, TensorFlow / Keras, scikit-learn, NumPy, pandas, Matplotlib, Pillow.
