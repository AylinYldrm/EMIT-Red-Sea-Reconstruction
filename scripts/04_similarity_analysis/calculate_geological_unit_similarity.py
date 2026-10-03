"""
Calculate EMIT-derived spectral-mineralogical similarity between
paired Arabian and Nubian geological units.

Final method used in the study
------------------------------
Pixel-level mineral detection:
    SMA >= 0.002

BCcomp:
    Bray-Curtis similarity calculated from the normalized
    detected-pixel mean SMA values of all 13 minerals.

    No 1% coverage filter is applied to BCcomp.

BCfrac:
    Bray-Curtis similarity calculated from the raw fractional
    coverage of detected pixels for all 13 minerals.

    Coverage fractions are not normalized to sum to one.
    No 1% coverage filter is applied to BCfrac.

Jaccard:
    Binary mineral presence/absence for all 13 minerals.

    A mineral is considered present at the geological-unit scale
    when pixels with SMA >= 0.002 occupy at least 1% of the valid
    SMA pixels in that unit.

The three indices are complementary measures of spectral-
mineralogical similarity and are not lithologic classifications.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# USER SETTINGS
# ============================================================

PROJECT_DIR = Path("path/to/project")

# Long-format polygon statistics generated from the EMIT
# 13-band mineral mosaic.
STATS_FILE = (
    PROJECT_DIR
    / "data"
    / "geological_unit_mineral_statistics.csv"
)

# Table identifying the Arabian and Nubian members of each pair.
PAIR_FILE = (
    PROJECT_DIR
    / "data"
    / "geological_unit_pairs.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "results"
    / "similarity_analysis"
)


# ============================================================
# COLUMN NAMES
# ============================================================

# Change these names only if your input CSV uses different headers.

UNIT_COLUMN = "Unit_ID"
MINERAL_COLUMN = "Mineral"

# Mean SMA calculated only from detected pixels
# where SMA >= 0.002.
MEAN_SMA_COLUMN = "Detected_Mean_SMA"

# Fraction of valid pixels where that mineral has SMA >= 0.002.
COVERAGE_COLUMN = "Coverage_fraction"

# Pair-table columns.
PAIR_ID_COLUMN = "Pair_ID"
ARABIA_COLUMN = "Arabia_ID"
NUBIA_COLUMN = "Nubia_ID"


# ============================================================
# ANALYSIS SETTINGS
# ============================================================

PIXEL_DETECTION_THRESHOLD = 0.002

# Used only for the Jaccard presence/absence calculation.
JACCARD_COVERAGE_THRESHOLD = 0.01


# ============================================================
# OUTPUT FILES
# ============================================================

NORMALIZED_COMPOSITION_FILE = (
    OUTPUT_DIR
    / "01_normalized_detected_mean_BCcomp_all13.csv"
)

JACCARD_PRESENCE_FILE = (
    OUTPUT_DIR
    / "02_Jaccard_presence_all13_1pct.csv"
)

SIMILARITY_FILE = (
    OUTPUT_DIR
    / "03_pair_three_similarity_indices.csv"
)


# ============================================================
# SIMILARITY FUNCTIONS
# ============================================================

def bray_curtis_similarity(vector_a, vector_b):
    """
    Return Bray-Curtis similarity:

        similarity = 1 - dissimilarity

    for two non-negative vectors.
    """

    a = np.asarray(
        vector_a,
        dtype=float,
    )

    b = np.asarray(
        vector_b,
        dtype=float,
    )

    denominator = np.sum(
        a + b
    )

    if denominator == 0:
        return np.nan

    dissimilarity = (
        np.sum(
            np.abs(
                a - b
            )
        )
        / denominator
    )

    return (
        1.0
        - dissimilarity
    )


def jaccard_similarity(presence_a, presence_b):
    """
    Calculate Jaccard similarity from two Boolean mineral-presence vectors.

    Shared absences do not contribute to the denominator.
    """

    a = np.asarray(
        presence_a,
        dtype=bool,
    )

    b = np.asarray(
        presence_b,
        dtype=bool,
    )

    intersection = np.sum(
        a & b
    )

    union = np.sum(
        a | b
    )

    if union == 0:
        return np.nan

    return (
        intersection
        / union
    )


# ============================================================
# READ INPUT TABLES
# ============================================================

stats = pd.read_csv(
    STATS_FILE
)

pairs = pd.read_csv(
    PAIR_FILE
)


required_stats_columns = [
    UNIT_COLUMN,
    MINERAL_COLUMN,
    MEAN_SMA_COLUMN,
    COVERAGE_COLUMN,
]

missing_stats = [
    column
    for column in required_stats_columns
    if column not in stats.columns
]

if missing_stats:
    raise ValueError(
        "Missing required columns in statistics table: "
        f"{missing_stats}"
    )


required_pair_columns = [
    PAIR_ID_COLUMN,
    ARABIA_COLUMN,
    NUBIA_COLUMN,
]

missing_pairs = [
    column
    for column in required_pair_columns
    if column not in pairs.columns
]

if missing_pairs:
    raise ValueError(
        "Missing required columns in pair table: "
        f"{missing_pairs}"
    )


# ============================================================
# CHECK THE 13 MINERALS
# ============================================================

minerals = sorted(
    stats[
        MINERAL_COLUMN
    ]
    .dropna()
    .unique()
    .tolist()
)

if len(minerals) != 13:
    raise ValueError(
        "Expected statistics for 13 mineral bands, "
        f"but found {len(minerals)}:\n{minerals}"
    )

print(
    "Minerals used in analysis:"
)

for number, mineral in enumerate(
    minerals,
    start=1,
):
    print(
        f"{number:02d}: {mineral}"
    )


# ============================================================
# BUILD DETECTED-PIXEL MEAN SMA MATRIX
# ============================================================

mean_matrix = (
    stats
    .pivot_table(
        index=UNIT_COLUMN,
        columns=MINERAL_COLUMN,
        values=MEAN_SMA_COLUMN,
        aggfunc="first",
    )
    .reindex(
        columns=minerals
    )
    .fillna(0.0)
)


# ============================================================
# NORMALIZE MEAN SMA FOR BCCOMP
# ============================================================

row_totals = (
    mean_matrix.sum(
        axis=1
    )
)

composition_matrix = (
    mean_matrix.div(
        row_totals.replace(
            0,
            np.nan,
        ),
        axis=0,
    )
    .fillna(0.0)
)


# ============================================================
# BUILD FRACTIONAL-COVERAGE MATRIX
# ============================================================

coverage_matrix = (
    stats
    .pivot_table(
        index=UNIT_COLUMN,
        columns=MINERAL_COLUMN,
        values=COVERAGE_COLUMN,
        aggfunc="first",
    )
    .reindex(
        columns=minerals
    )
    .fillna(0.0)
)


# IMPORTANT:
# BCfrac uses these raw fractional-coverage values.
# They are NOT normalized to sum to one.


# ============================================================
# JACCARD PRESENCE MATRIX
# ============================================================

presence_matrix = (
    coverage_matrix
    >= JACCARD_COVERAGE_THRESHOLD
)


# ============================================================
# VERIFY ALL PAIRED UNITS ARE AVAILABLE
# ============================================================

available_units = set(
    composition_matrix.index
)

requested_units = set(
    pairs[
        ARABIA_COLUMN
    ].astype(str)
).union(
    set(
        pairs[
            NUBIA_COLUMN
        ].astype(str)
    )
)

available_units_string = set(
    composition_matrix.index.astype(
        str
    )
)

missing_units = (
    requested_units
    - available_units_string
)

if missing_units:
    raise ValueError(
        "The following paired geological units were not found "
        f"in the statistics table:\n{sorted(missing_units)}"
    )


# Convert unit indices to strings for consistent lookup.
composition_matrix.index = (
    composition_matrix.index.astype(
        str
    )
)

coverage_matrix.index = (
    coverage_matrix.index.astype(
        str
    )
)

presence_matrix.index = (
    presence_matrix.index.astype(
        str
    )
)


# ============================================================
# CALCULATE THE THREE SIMILARITY INDICES
# ============================================================

similarity_rows = []


for _, pair in pairs.iterrows():

    pair_id = pair[
        PAIR_ID_COLUMN
    ]

    arabia_id = str(
        pair[
            ARABIA_COLUMN
        ]
    )

    nubia_id = str(
        pair[
            NUBIA_COLUMN
        ]
    )

    # --------------------------------------------------------
    # BCCOMP
    # normalized detected-pixel mean SMA
    # --------------------------------------------------------

    arabia_composition = (
        composition_matrix.loc[
            arabia_id
        ].values
    )

    nubia_composition = (
        composition_matrix.loc[
            nubia_id
        ].values
    )

    bccomp = bray_curtis_similarity(
        arabia_composition,
        nubia_composition,
    )


    # --------------------------------------------------------
    # BCFRAC
    # raw detected-pixel fractional coverage
    # --------------------------------------------------------

    arabia_coverage = (
        coverage_matrix.loc[
            arabia_id
        ].values
    )

    nubia_coverage = (
        coverage_matrix.loc[
            nubia_id
        ].values
    )

    bcfrac = bray_curtis_similarity(
        arabia_coverage,
        nubia_coverage,
    )


    # --------------------------------------------------------
    # JACCARD
    # presence if detected-pixel coverage >= 1%
    # --------------------------------------------------------

    arabia_presence = (
        presence_matrix.loc[
            arabia_id
        ].values
    )

    nubia_presence = (
        presence_matrix.loc[
            nubia_id
        ].values
    )

    jaccard = jaccard_similarity(
        arabia_presence,
        nubia_presence,
    )


    similarity_rows.append(
        {
            "Pair_ID": pair_id,
            "Arabia_ID": arabia_id,
            "Nubia_ID": nubia_id,
            "BCcomp": bccomp,
            "BCfrac": bcfrac,
            "Jaccard": jaccard,
        }
    )


similarity_df = pd.DataFrame(
    similarity_rows
)


# ============================================================
# SAVE FINAL PRODUCTS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


composition_matrix.to_csv(
    NORMALIZED_COMPOSITION_FILE
)


presence_matrix.astype(
    int
).to_csv(
    JACCARD_PRESENCE_FILE
)


similarity_df.to_csv(
    SIMILARITY_FILE,
    index=False,
)


# ============================================================
# COMPLETE
# ============================================================

print(
    "\nSimilarity analysis complete."
)

print(
    "\nNormalized composition matrix:"
)

print(
    NORMALIZED_COMPOSITION_FILE
)

print(
    "\nJaccard presence matrix:"
)

print(
    JACCARD_PRESENCE_FILE
)

print(
    "\nThree similarity indices:"
)

print(
    SIMILARITY_FILE
)
