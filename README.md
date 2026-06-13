# X-Seg Model

X-Seg is a model for ECG Segmentation. It locates the heart activity, and classify it as P, QRS, or T.

We extract the Encoder from the ecg_reconstruction project (MAE), and attach it with the YOLO head.

## Training

```bash
python train.py --epochs 30 --batch-size 32 --freeze-epochs 3 --ckpt-every 5
```

## Inferencing

```bash
python inference.py --json <filename here>.json --plot ./result/out.png --json-out ./result/dets.json
```

If you want to compare the prediction against the ground truth include ``--show-gt``, and use ``--lead <input a number between 0-11>`` to select the lead index to plot. Default will plot lead II (index = 1).

## Current Performance (tested on 3000 unseen patients)

|class  |precision | recall |     F1 |
--------|----------|--------|--------|
|P      |  0.918   |  0.921 |  0.920 |
|QRS    |  0.971   |  0.975 |  0.973 |
|T      |  0.925   |  0.938 |  0.931 |
|Avg    |  0.938   |  0.945 |  0.941 |