# X-Seg Model

X-Seg is a model for ECG Segmentation. It locates the heart activity, and classify it as P, QRS, or T.

We extract the Encoder from the ecg_reconstruction project (MAE), and attach it with the YOLO head.