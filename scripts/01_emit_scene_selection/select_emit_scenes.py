"""
EMIT scene screening and ranking used for the Red Sea study.

Scene-selection logic described in the manuscript:

1. Exclude scenes with more than 30% cloud cover.
2. Rank remaining candidate scenes by:
   a. lower cloud cover,
   b. greater spatial coverage,
   c. lower solar zenith angle.
"""

from pathlib import Path
import pandas as pd


# ------------------------------------------------------------
# USER SETTINGS
# ------------------------------------------------------------

MAX_CLOUD_COVER = 30.0

INPUT_CSV = Path("candidate_emit_scenes.csv")
OUTPUT_CSV = Path("selected_emit_scenes.csv")


# ------------------------------------------------------------
# SCENE SCREENING AND RANKING
# ------------------------------------------------------------

def rank_emit_scenes(scene_table):
    """
    Screen and rank candidate EMIT scenes.

    Required columns
    ----------------
    granule_id
        EMIT granule identifier.

    cloud_cover
        Scene-level cloud cover in percent.

    coverage_fraction
        Fraction of the target area covered by the scene.
        Larger values indicate greater spatial coverage.

    solar_zenith_angle
        Scene-level solar zenith angle in degrees.
        Smaller values indicate higher solar elevation.
    """

    required_columns = [
        "granule_id",
        "cloud_cover",
        "coverage_fraction",
        "solar_zenith_angle",
    ]

    missing = [
        column
        for column in required_columns
        if column not in scene_table.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Exclude scenes with >30% cloud cover.
    screened = scene_table.loc[
        scene_table["cloud_cover"] <= MAX_CLOUD_COVER
    ].copy()

    # Rank candidates according to the manuscript:
    # 1. lower cloud cover
    # 2. greater spatial coverage
    # 3. lower solar zenith angle
    screened = screened.sort_values(
        by=[
            "cloud_cover",
            "coverage_fraction",
            "solar_zenith_angle",
        ],
        ascending=[
            True,   # lower cloud cover preferred
            False,  # greater coverage preferred
            True,   # lower solar zenith angle preferred
        ],
    ).reset_index(drop=True)

    screened.insert(
        0,
        "rank",
        range(1, len(screened) + 1),
    )

    return screened


# ------------------------------------------------------------
# RUN
# ------------------------------------------------------------

if __name__ == "__main__":

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Candidate-scene table not found: {INPUT_CSV}"
        )

    candidates = pd.read_csv(INPUT_CSV)

    selected = rank_emit_scenes(candidates)

    selected.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    print(f"Candidate scenes: {len(candidates)}")
    print(f"Scenes after cloud screening: {len(selected)}")
    print(f"Saved ranked scene table: {OUTPUT_CSV}")
