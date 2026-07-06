import splitfolders

splitfolders.ratio(
    "dataset/train",
    output="dataset_new",
    seed=42,
    ratio=(0.8, 0.1, 0.1)
)