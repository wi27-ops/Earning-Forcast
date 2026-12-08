from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from datasets import load_dataset
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/settings.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def detect_truncation(text: str | None, min_chars: int, endings: list[str]) -> tuple[bool, str]:
    if not text or not text.strip():
        return True, "empty_text"
    cleaned = text.strip()
    if len(cleaned) < min_chars:
        return True, f"short_text(<{min_chars})"
    for suffix in endings:
        if cleaned.endswith(suffix):
            return True, f"ends_with({suffix})"
    if cleaned[-1] not in {".", "!", "?", '"', "'", ")", "]"}:
        return True, "unterminated_sentence"
    return False, "ok"


def extract_text_from_record(record: dict[str, Any]) -> tuple[str, bool]:
    structured = record.get("structured_content")
    if structured:
        if isinstance(structured, str):
            try:
                parsed = json.loads(structured)
            except json.JSONDecodeError:
                return structured, True
        else:
            parsed = structured

        if isinstance(parsed, list):
            parts = []
            for turn in parsed:
                if isinstance(turn, dict):
                    speaker = turn.get("speaker") or turn.get("name") or ""
                    speech = turn.get("speech") or turn.get("content") or turn.get("text") or ""
                    if speech:
                        prefix = f"[{speaker}] " if speaker else ""
                        parts.append(f"{prefix}{speech}")
                elif isinstance(turn, str):
                    parts.append(turn)
            if parts:
                return "\n".join(parts), True
        elif isinstance(parsed, dict):
            return json.dumps(parsed, ensure_ascii=False), True

    for col in ("content", "transcript", "text"):
        val = record.get(col)
        if isinstance(val, str) and val.strip():
            return val, False

    return "", False


def ingest_primary_sp500(cfg: dict[str, Any], out_dir: Path) -> pl.DataFrame:
    dataset_name = cfg["datasets"]["primary"]
    target_tickers = {t.upper() for t in cfg["tickers"]}
    min_chars = cfg["ingestion"]["min_char_length"]
    endings = cfg["ingestion"]["truncation_endings"]

    logger.info("Streaming primary dataset '%s' for %d tickers...", dataset_name, len(target_tickers))
    stream = load_dataset(dataset_name, split="train", streaming=True)

    rows: list[dict[str, Any]] = []
    scanned = 0

    for rec in tqdm(stream, desc="Scanning S&P 500 transcripts"):
        scanned += 1
        ticker = str(rec.get("symbol") or rec.get("ticker") or "").upper().strip()
        if ticker not in target_tickers:
            continue

        raw_text, has_structured = extract_text_from_record(rec)
        is_truncated, trunc_reason = detect_truncation(raw_text, min_chars, endings)

        rows.append(
            {
                "source": dataset_name,
                "ticker": ticker,
                "company_name": rec.get("company_name") or rec.get("company") or ticker,
                "year": rec.get("year"),
                "quarter": rec.get("quarter"),
                "date": str(rec.get("date") or ""),
                "has_structured_content": has_structured,
                "char_len": len(raw_text),
                "is_truncated": is_truncated,
                "truncation_reason": trunc_reason,
                "raw_text": raw_text,
            }
        )

    logger.info("Scanned %d total records -> matched %d transcripts.", scanned, len(rows))

    df = pl.DataFrame(rows)
    out_path = out_dir / "sp500_14_tickers_raw.parquet"
    df.write_parquet(out_path)
    logger.info("Saved primary dataset to %s", out_path)
    return df


def ingest_auxiliary_datasets(cfg: dict[str, Any], out_dir: Path) -> None:
    for key in ("sandbox", "noisy"):
        ds_name = cfg["datasets"][key]
        logger.info("Loading auxiliary dataset '%s'...", ds_name)
        ds = load_dataset(ds_name)
        records = []
        for split_name in ds.keys():
            for rec in ds[split_name]:
                row = {"split": split_name}
                for k, v in rec.items():
                    row[k] = v if isinstance(v, (str, int, float, bool)) or v is None else json.dumps(v, ensure_ascii=False)
                records.append(row)

        df = pl.DataFrame(records)
        safe_name = ds_name.replace("/", "__")
        out_path = out_dir / f"{key}__{safe_name}.parquet"
        df.write_parquet(out_path)
        logger.info("Saved %d rows to %s", df.height, out_path)


def print_audit_summary(df: pl.DataFrame) -> None:
    if df.is_empty():
        logger.warning("No matching records found. Check ticker column names in the HF schema.")
        return

    summary = (
        df.group_by("ticker")
        .agg(
            pl.len().alias("total_transcripts"),
            pl.col("year").min().alias("min_year"),
            pl.col("year").max().alias("max_year"),
            pl.col("has_structured_content").sum().alias("structured_count"),
            pl.col("is_truncated").sum().alias("truncated_count"),
            pl.col("char_len").median().cast(pl.Int64).alias("median_chars"),
        )
        .sort("total_transcripts", descending=True)
    )
    print("\n=== INGESTION AUDIT SUMMARY (14 TARGET TICKERS) ===")
    print(summary)


def main() -> None:
    cfg = load_config()
    out_dir = Path(cfg["ingestion"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ingest_auxiliary_datasets(cfg, out_dir)
    df_primary = ingest_primary_sp500(cfg, out_dir)
    print_audit_summary(df_primary)


if __name__ == "__main__":
    main()
