"""Dataset splitting by physical object_id and public dataset label mappings."""

from __future__ import annotations

from sklearn.model_selection import GroupShuffleSplit

from segregator.data.collector import SampleRecord

# Standard label mappings for public datasets (verify licenses before commercial use:
# TrashNet = MIT-like/academic; TACO = CC BY 4.0)
TRASHNET_TO_TARGET: dict[str, str] = {
    "plastic": "plastic",
    "paper": "paper_cardboard",
    "cardboard": "paper_cardboard",
    "metal": "metal",
    "glass": "glass",
    "trash": "other_reject",
}

TACO_TO_TARGET: dict[str, str] = {
    "Plastic": "plastic",
    "Paper": "paper_cardboard",
    "Carton": "paper_cardboard",
    "Metal": "metal",
    "Aluminium": "metal",
    "Glass": "glass",
    "Other": "other_reject",
}


def split_by_object(
    records: list[SampleRecord],
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Split records into train and test sets grouped by physical object_id.

    Ensures frames from the same physical object never appear in both train and test.
    """
    if len(records) < 2:
        raise ValueError("Need at least 2 records to split")
    groups = [r.object_id for r in records]
    unique_groups = set(groups)
    if len(unique_groups) < 2:
        raise ValueError("Need at least 2 distinct object_ids to split by object")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(records, groups=groups))
    train = [records[i] for i in train_idx]
    test = [records[i] for i in test_idx]
    return train, test
