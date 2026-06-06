"""
Brain Tumor Detection - source package.

Modules
-------
utils                  Config, logging, reproducibility, fs helpers.
data_loader            Kaggle download + stratified train/val/test split.
preprocessing          Generators, augmentation, class weights, EDA plots.
models                 CNN / ResNet50 / EfficientNetB0 builders.
train_engine           Shared two-phase training engine + curve plots.
train_cnn              Custom CNN entrypoint.
train_resnet           ResNet50 entrypoint.
train_efficientnet     EfficientNetB0 entrypoint.
evaluate               Metrics, confusion matrices, ROC, comparison table.
gradcam                Grad-CAM heatmaps + overlays.
predict                Inference wrapper (BrainTumorPredictor).
hyperparameter_search  Grid search + comparison table.
"""

__version__ = "1.0.0"
