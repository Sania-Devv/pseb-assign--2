"""
Take-Home Exercise Starter: Pure Pandas + NumPy + SQLite service
================================================================
Fill in each `# TODO` below using the hints, then verify with:
  pytest -v week2/day2/04_takehome_karachi_housing/tests/test_housing.py
"""

import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

# Use this mapping in Task 1 to standardize messy raw neighborhood strings
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:

    # 1. Copy raw data
    clean = raw_listings_df.copy()
    initial_rows = len(clean)

    # 2. Remove duplicate listings
    clean = clean.drop_duplicates(subset=["listing_id"]).copy()
    duplicates_removed = initial_rows - len(clean)

    # 3. Normalize area names
    clean["area_name"] = (
        clean["area_raw"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(AREA_MAP)
    )

    area_lookup = dict(
        zip(areas_df["area_name"], areas_df["area_id"])
    )
    clean["area_id"] = clean["area_name"].map(area_lookup)

    # 4. Remove invalid prices
    before = len(clean)
    clean = clean[clean["price_crore"] > 0].copy()
    negative_prices_dropped = before - len(clean)

    # 5. Remove price outliers using IQR
    q1 = clean["price_crore"].quantile(0.25)
    q3 = clean["price_crore"].quantile(0.75)
    iqr = q3 - q1
    upper_limit = q3 + (1.5 * iqr)

    before = len(clean)
    clean = clean[clean["price_crore"] <= upper_limit].copy()
    outlier_prices_dropped = before - len(clean)

    # 6. Keep missing year_built values
    missing_year_built_kept = int(clean["year_built"].isna().sum())

    # 7. Select required columns
    columns = [
        "listing_id",
        "title",
        "area_id",
        "area_name",
        "bedrooms",
        "baths",
        "sqft",
        "price_crore",
        "year_built",
    ]
    clean_listings = clean[columns].copy()

    # 8. Create quality report
    report = {
    "raw_listings": int(initial_rows),
    "duplicates_removed": int(duplicates_removed),
    "negative_prices_dropped": int(negative_prices_dropped),
    "outlier_prices_dropped": int(outlier_prices_dropped),
    "missing_year_built_kept": missing_year_built_kept,
    "clean_listings": int(len(clean_listings)),
    }
    # 9. Save data in SQLite
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        areas_df.to_sql("areas", conn, if_exists="replace", index=False)
        clean_listings.to_sql(
            "listings", conn, if_exists="replace", index=False
        )

    # 10. Save quality report
    report_path = db_path.parent / "quality_report.json"
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return clean_listings, report

    


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Task 2a: Return all clean listings joined with neighborhood zone."""

    sql = """
        SELECT
            l.listing_id,
            l.title,
            a.area_name,
            a.zone,
            l.bedrooms,
            l.baths,
            l.sqft,
            l.price_crore,
            l.year_built
        FROM listings AS l
        INNER JOIN areas AS a
            ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC
    """

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
    """Task 2b: Summarize listings by neighborhood."""

    sql = """
        SELECT
            a.area_name,
            a.zone,
            COUNT(l.listing_id) AS listing_count,
            ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
            ROUND(AVG(l.sqft), 0) AS avg_sqft
        FROM listings AS l
        INNER JOIN areas AS a
            ON l.area_id = a.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC
    """

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            sql,
            conn,
            params=(min_listings,)
        )


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Task 2c: Find neighborhoods with zero listings."""

    sql = """
        SELECT
            a.area_id,
            a.area_name,
            a.zone
        FROM areas AS a
        LEFT JOIN listings AS l
            ON a.area_id = l.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name ASC
    """

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Rank closest Karachi homes using Min-Max Scaling
    and Euclidean Distance.
    """

    # 1. Select matching features and convert to NumPy array
    raw_matrix = listings_df[MATCH_FEATURE_COLS].to_numpy(
        dtype=np.float64
    )

    # 2. Find minimum and maximum values
    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)

    # 3. Calculate range safely
    safe_span = np.where(
        col_max - col_min == 0,
        1.0,
        col_max - col_min
    )

    # 4. Normalize house data between 0 and 1
    norm_matrix = (raw_matrix - col_min) / safe_span

    # 5. Create and normalize buyer's target
    target_raw = np.array([
        float(target_bedrooms),
        float(target_sqft),
        float(target_price_crore)
    ])

    target_norm = (target_raw - col_min) / safe_span

    # 6. Calculate Euclidean distance and match percentage
    match_scores = []

    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))

    for i in range(len(norm_matrix)):
        dist = float(
            np.linalg.norm(norm_matrix[i] - target_norm)
        )

        match_pct = round(
            max(0.0, 1.0 - dist / max_dist) * 100,
            1
        )

        match_scores.append(match_pct)

    # 7. Attach scores to original listings
    ranked = listings_df.copy()
    ranked["match_pct"] = match_scores

    # 8. Sort best matches first
    ranked = ranked.sort_values(
        by="match_pct",
        ascending=False
    )

    return ranked.head(top_n).reset_index(drop=True)
