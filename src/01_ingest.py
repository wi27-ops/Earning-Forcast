import json
from pathlib import Path

import polars as pl
import yaml
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm


def load_config(path: str = "config/settings.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_transcript_text(row: dict) -> tuple[str, bool]:
    """Return (text, used_structured_content)."""
    structured = row.get("structured_content")

    if isinstance(structured, str) and structured.strip():
        try:
            structured = json.loads(structured)
        except json.JSONDecodeError:
            return structured, True

    if isinstance(structured, list) and len(structured) > 0:
        lines = []
        for turn in structured:
            if isinstance(turn, dict):
                speaker = turn.get("speaker") or turn.get("name") or ""
                speech = turn.get("speech") or turn.get("content") or turn.get("text") or ""
                if speech:
                    lines.append(f"[{speaker}] {speech}" if speaker else speech)
            elif isinstance(turn, str) and turn.strip():
                lines.append(turn.strip())
        if lines:
            return "\n".join(lines), True

    for field in ("content", "transcript", "text"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value, False

    return "", False


def looks_truncated(text: str, min_chars: int, bad_endings: list[str]) -> tuple[bool, str]:
    """Simple heuristic to flag possibly cut-off transcripts."""
    text = text.strip()
    if not text:
        return True, "empty"
    if len(text) < min_chars:
        return True, "too_short"
    for ending in bad_endings:
        if text.endswith(ending):
            return True, f"ends_with_{ending}"
    if text[-1] not in ".!?\"')]":
        return True, "no_ending_punctuation"
    return False, "ok"


def ingest_sp500(cfg: dict, output_dir: Path) -> pl.DataFrame:
    """Stream the big S&P 500 dataset and keep only the target tickers."""
    dataset_name = cfg["datasets"]["primary"]
    target_tickers = {ticker.upper() for ticker in cfg["tickers"]}
    min_chars = cfg["ingestion"]["min_char_length"]
    bad_endings = cfg["ingestion"]["truncation_endings"]

    stream = load_dataset(dataset_name, split="train", streaming=True)
    kept_rows = []

    for row in tqdm(stream, desc="Reading S&P 500"):
        ticker = str(row.get("symbol") or row.get("ticker") or "").upper().strip()
        if ticker not in target_tickers:
            continue

        text, used_structured = get_transcript_text(row)
        is_trunc, reason = looks_truncated(text, min_chars, bad_endings)

        kept_rows.append(
            {
                "ticker": ticker,
                "company": row.get("company_name") or row.get("company") or ticker,
                "year": row.get("year"),
                "quarter": row.get("quarter"),
                "date": str(row.get("date") or ""),
                "used_structured": used_structured,
                "char_len": len(text),
                "is_truncated": is_trunc,
                "trunc_reason": reason,
                "raw_text": text,
            }
        )

    df = pl.DataFrame(kept_rows)
    df.write_parquet(output_dir / "sp500_14_tickers_raw.parquet")
    return df


def load_dataset_fallback_files(ds_name: str):
    """If load_dataset fails due to a legacy script, load data files directly from the repo."""
    api = HfApi()
    files = api.list_repo_files(repo_id=ds_name, repo_type="dataset")

    data_files = [
        f for f in files
        if f.endswith((".parquet", ".csv", ".json", ".jsonl"))
    ]
    if not data_files:
        raise RuntimeError(f"No direct data files found in {ds_name}. Files: {files}")

    parquet_files = [f for f in data_files if f.endswith(".parquet")]
    csv_files = [f for f in data_files if f.endswith(".csv")]
    json_files = [f for f in data_files if f.endswith((".json", ".jsonl"))]

    if parquet_files:
        local_paths = [hf_hub_download(ds_name, f, repo_type="dataset") for f in parquet_files]
        return load_dataset("parquet", data_files=local_paths)
    if csv_files:
        local_paths = [hf_hub_download(ds_name, f, repo_type="dataset") for f in csv_files]
        return load_dataset("csv", data_files=local_paths)

    local_paths = [hf_hub_download(ds_name, f, repo_type="dataset") for f in json_files]
    return load_dataset("json", data_files=local_paths)


def ingest_small_datasets(cfg: dict, output_dir: Path) -> None:
    """Download the smaller datasets used for quick testing and noise inspection."""
    for key in ("sandbox", "noisy"):
        ds_name = cfg["datasets"][key]
        print(f"Loading auxiliary dataset: {ds_name}")
        try:
            ds = load_dataset(ds_name)
        except Exception as exc:
            print(f"Standard load_dataset failed for {ds_name} ({exc}). Trying direct data files...")
            try:
                ds = load_dataset_fallback_files(ds_name)
            except Exception as fallback_exc:
                print(f"Skipping {ds_name}: could not load automatically ({fallback_exc})")
                continue

        rows = []
        for split_name, split_data in ds.items():
            for item in split_data:
                clean_item = {"split": split_name}
                for col, val in item.items():
                    if isinstance(val, (list, dict)):
                        clean_item[col] = json.dumps(val, ensure_ascii=False)
                    else:
                        clean_item[col] = val
                rows.append(clean_item)

        safe_name = ds_name.replace("/", "__")
        pl.DataFrame(rows).write_parquet(output_dir / f"{key}__{safe_name}.parquet")
        print(f"Saved {len(rows)} rows for {ds_name}")


def print_summary(df: pl.DataFrame) -> None:
    if df.is_empty():
        print("No rows matched your tickers. Check the ticker column name in the dataset.")
        return

    summary = (
        df.group_by("ticker")
        .agg(
            pl.len().alias("transcripts"),
            pl.col("year").min().alias("from_year"),
            pl.col("year").max().alias("to_year"),
            pl.col("is_truncated").sum().alias("truncated"),
            pl.col("char_len").median().cast(pl.Int64).alias("median_chars"),
        )
        .sort("transcripts", descending=True)
    )
    print("\n--- Summary per ticker ---")
    print(summary)


def main() -> None:
    cfg = load_config()
    output_dir = Path(cfg["ingestion"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    ingest_small_datasets(cfg, output_dir)
    df_sp500 = ingest_sp500(cfg, output_dir)
    print_summary(df_sp500)


if __name__ == "__main__":
    main()
