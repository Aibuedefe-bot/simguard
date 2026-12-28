"""One stratified 60/20/20 split, shared by every model."""
from sklearn.model_selection import train_test_split

from src.config import CONFIG, SEED, TARGET


def split(df):
    """Return train, validation and test frames, each at the natural fraud rate."""
    val, test = CONFIG["split"]["validation"], CONFIG["split"]["test"]
    rest, test_df = train_test_split(df, test_size=test, stratify=df[TARGET], random_state=SEED)
    train_df, val_df = train_test_split(rest, test_size=val / (1 - test), stratify=rest[TARGET], random_state=SEED)
    return train_df, val_df, test_df
