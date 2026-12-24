"""
Split the Bike Sharing hourly data by time.

    reference.csv : everything before the cutoff (default: all of 2011).
                    Used to train the model, and later as the "normal"
                    baseline for drift detection.
    current.csv   : everything from the cutoff on (default: all of 2012).
                    Plays the role of new data arriving after deployment.

Why by time and not randomly: a deployed model is trained on the past and
used on the future. A random split would mix 2012 rows into training, so the
model would "see the future" and test results would look too good (leakage).

Run from the project root:
    python src/split_data.py
    python src/split_data.py --cutoff 2012-07-01
"""

import argparse
from pathlib import Path

import pandas as pd

# Defaults. Can be overridden from the command line (see parse_args).
DEFAULT_INPUT = Path("data/raw/hour.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_CUTOFF = "2012-01-01"  # first day that belongs to "current"


def parse_args() -> argparse.Namespace:
    """Read options from the command line, falling back to the defaults."""
    parser = argparse.ArgumentParser(description="Time-based split of the bike sharing data.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to hour.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Folder for the two output files")
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF, help="Rows on or after this date go to current.csv")
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    """Load the CSV with the date column as real dates, sorted in time order."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    # Without parse_dates, 'dteday' would be plain text and date comparisons wouldn't work.
    df = pd.read_csv(path, parse_dates=["dteday"])

    # Sort by day, then hour, so both output files are in true chronological order.
    return df.sort_values(["dteday", "hr"]).reset_index(drop=True)


def split_by_time(df: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Everything before the cutoff is reference, everything from the cutoff on is current."""
    cutoff_date = pd.Timestamp(cutoff)
    reference = df[df["dteday"] < cutoff_date]   # boolean mask: keep rows where the condition is True
    current = df[df["dteday"] >= cutoff_date]
    return reference, current


def validate_split(df: pd.DataFrame, reference: pd.DataFrame, current: pd.DataFrame) -> None:
    """Stop with an error if the split is wrong, instead of silently passing bad data on."""
    if reference.empty or current.empty:
        raise ValueError("One of the splits is empty. Check the cutoff date.")
    if len(reference) + len(current) != len(df):
        raise ValueError("Rows were lost or duplicated during the split.")
    if reference["dteday"].max() >= current["dteday"].min():
        raise ValueError("Reference and current overlap in time: this would leak future data.")


def summarize(name: str, part: pd.DataFrame) -> None:
    """Print a one-line summary so a run can be checked at a glance."""
    print(
        f"{name:<10} rows={len(part):>6}  "
        f"dates={part['dteday'].min().date()} -> {part['dteday'].max().date()}  "
        f"mean hourly rentals={part['cnt'].mean():.1f}"
    )


def main() -> None:
    args = parse_args()

    df = load_data(args.input)
    reference, current = split_by_time(df, args.cutoff)
    validate_split(df, reference, current)

    args.output_dir.mkdir(parents=True, exist_ok=True)   # create data/processed if missing
    reference.to_csv(args.output_dir / "reference.csv", index=False)
    current.to_csv(args.output_dir / "current.csv", index=False)

    summarize("reference", reference)
    summarize("current", current)
    print(f"Written to {args.output_dir}/")


# Runs main() only when the file is executed directly, not when it's imported by another script.
if __name__ == "__main__":
    main()
