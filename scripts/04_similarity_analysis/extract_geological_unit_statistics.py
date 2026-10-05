"""
Extract polygon-level EMIT mineral-abundance statistics.

This script demonstrates how geological-unit polygons can be used to
extract statistics from the final 13-band EMIT spectral mineral abundance
(SMA) mosaic.

Example polygon attributes
--------------------------
The example shapefile supplied with this repository contains:

Granite_ID
    Unique polygon identifier.

Granite_Na
    Geological-unit / granite name.

Side
    Red Sea margin: Arabia or Nubia.

Users may substitute their own polygon dataset. If their attribute names
differ, they only need to update the field-name settings below.

Analysis
--------
For each polygon and each of the 13 mineral bands:

1. Identify valid EMIT mosaic pixels inside the polygon.
2. Define a mineral detection as:

       SMA >= 0.002

3. Calculate:

       Detected_Mean_SMA
           Mean SMA of detected pixels only.

       Detected_SD_SMA
           Population standard deviation of detected pixels only.

       Detected_Pixel_Count
           Number of pixels satisfying SMA >= 0.002.

       Valid_Pixel_Count
           Total number of valid EMIT pixels within the polygon.

       Coverage_fraction
           Detected_Pixel_Count / Valid_Pixel_Count

The resulting table is used in the subsequent similarity workflow:

BCcomp
    Bray-Curtis similarity of normalized detected-pixel mean SMA.

BCfrac
    Bray-Curtis similarity of raw mineral coverage fractions.

Jaccard
    Mineral presence/absence, where presence requires coverage >= 0.01.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.mask import mask
from shapely.geometry import mapping


# ============================================================
# USER SETTINGS
# ============================================================

# Repository root.
#
# Script location:
# scripts/04_similarity_analysis/extract_geological_unit_statistics.py
PROJECT_DIR = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------
# FINAL 13-BAND EMIT MOSAIC
# ------------------------------------------------------------

MOSAIC_FILE = (
    PROJECT_DIR
    / "results"
    / "emit_mosaic"
    / "EMIT_13band_quality_coveragefirst.tif"
)


# ------------------------------------------------------------
# EXAMPLE GEOLOGICAL POLYGONS
# ------------------------------------------------------------
#
# The GitHub repository contains:
#
# data/example_polygons.zip
#
# Before running this script, unzip that archive so that:
#
# data/example_polygons/example_polygons.shp
#
# exists.
#
POLYGON_FILE = (
    PROJECT_DIR
    / "data"
    / "example_polygons"
    / "example_polygons.shp"
)


# ------------------------------------------------------------
# POLYGON ATTRIBUTE FIELDS
# ------------------------------------------------------------
#
# These correspond to the example shapefile included with
# this repository.
#
UNIT_ID_FIELD = "Granite_ID"
UNIT_NAME_FIELD = "Granite_Na"
SIDE_FIELD = "Side"


# ------------------------------------------------------------
# ANALYSIS SETTINGS
# ------------------------------------------------------------

# Pixel-level mineral-detection threshold used in the study.
DETECTION_THRESHOLD = 0.002


# False means that the pixel center must fall inside the polygon.
#
# This is more conservative than including every raster cell
# touched by a polygon boundary.
ALL_TOUCHED = False


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

OUTPUT_DIR = (
    PROJECT_DIR
    / "results"
    / "geological_unit_statistics"
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "geological_unit_mineral_statistics.csv"
)


# ============================================================
# CHECK INPUTS
# ============================================================

if not MOSAIC_FILE.exists():

    raise FileNotFoundError(
        "Final EMIT mosaic was not found:\n"
        f"{MOSAIC_FILE}"
    )


if not POLYGON_FILE.exists():

    raise FileNotFoundError(
        "Example geological polygon file was not found:\n"
        f"{POLYGON_FILE}\n\n"
        "Unzip data/example_polygons.zip before running "
        "this script."
    )


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# READ POLYGONS
# ============================================================

units = gpd.read_file(
    POLYGON_FILE
)


required_columns = [
    UNIT_ID_FIELD,
    UNIT_NAME_FIELD,
    SIDE_FIELD,
]


for column in required_columns:

    if column not in units.columns:

        raise ValueError(
            f"Required polygon field '{column}' is missing.\n\n"
            f"Available fields:\n{list(units.columns)}"
        )


if units.empty:

    raise ValueError(
        "The polygon dataset contains no features."
    )


# Remove missing or empty geometries.
units = units[
    units.geometry.notna()
].copy()


units = units[
    ~units.geometry.is_empty
].copy()


if units.empty:

    raise ValueError(
        "No valid polygon geometries were found."
    )


# ============================================================
# OPEN EMIT MOSAIC
# ============================================================

results = []


with rasterio.open(
    MOSAIC_FILE
) as src:

    # --------------------------------------------------------
    # CHECK MOSAIC
    # --------------------------------------------------------

    if src.count != 13:

        raise ValueError(
            "Expected a 13-band EMIT mosaic, "
            f"but found {src.count} bands."
        )


    if units.crs is None:

        raise ValueError(
            "The polygon dataset does not have a CRS."
        )


    # Reproject polygons to the mosaic CRS.
    units = units.to_crs(
        src.crs
    )


    # --------------------------------------------------------
    # GET MINERAL BAND NAMES
    # --------------------------------------------------------

    mineral_names = []


    for band_number, description in enumerate(
        src.descriptions,
        start=1,
    ):

        if (
            description is None
            or str(description).strip() == ""
        ):

            mineral_names.append(
                f"Band_{band_number:02d}"
            )

        else:

            mineral_names.append(
                str(description)
            )


    print(
        "\nMineral bands:"
    )


    for index, mineral in enumerate(
        mineral_names,
        start=1,
    ):

        print(
            f"{index:02d}: {mineral}"
        )


    print(
        "\nPolygons to process:",
        len(units),
    )


    # ========================================================
    # PROCESS EACH POLYGON
    # ========================================================

    for _, polygon_row in units.iterrows():

        unit_id = (
            polygon_row[
                UNIT_ID_FIELD
            ]
        )


        unit_name = (
            polygon_row[
                UNIT_NAME_FIELD
            ]
        )


        side = (
            polygon_row[
                SIDE_FIELD
            ]
        )


        geometry = (
            polygon_row.geometry
        )


        print(
            "\nProcessing:",
            unit_id,
            "-",
            unit_name,
            "-",
            side,
        )


        # ----------------------------------------------------
        # EXTRACT MOSAIC WITHIN POLYGON
        # ----------------------------------------------------
        #
        # filled=False produces a masked array.
        #
        # Raster NoData and pixels outside the polygon therefore
        # remain masked.
        #

        try:

            clipped, _ = mask(
                src,
                [
                    mapping(
                        geometry
                    )
                ],
                crop=True,
                filled=False,
                all_touched=ALL_TOUCHED,
            )


        except ValueError:

            print(
                "  Polygon does not overlap the EMIT mosaic."
            )


            for mineral_name in mineral_names:

                results.append(
                    {
                        "Unit_ID": unit_id,
                        "Geo_Name": unit_name,
                        "Side": side,
                        "Mineral": mineral_name,
                        "Valid_Pixel_Count": 0,
                        "Detected_Pixel_Count": 0,
                        "Detected_Mean_SMA": np.nan,
                        "Detected_SD_SMA": np.nan,
                        "Coverage_fraction": np.nan,
                    }
                )


            continue


        # ----------------------------------------------------
        # PREPARE VALID-PIXEL MASK
        # ----------------------------------------------------

        data = np.ma.asarray(
            clipped
        )


        data_mask = np.ma.getmaskarray(
            data
        )


        values = np.asarray(
            data.data,
            dtype="float32",
        )


        finite = np.isfinite(
            values
        )


        # Require all 13 mineral bands to be valid.
        #
        # This is consistent with the footprint-masked mosaic:
        #
        # zero    = valid observation
        # NoData  = no valid EMIT retrieval
        #
        valid_pixel = np.all(
            (~data_mask)
            & finite,
            axis=0,
        )


        valid_pixel_count = int(
            valid_pixel.sum()
        )


        print(
            "  Valid EMIT pixels:",
            valid_pixel_count,
        )


        # ====================================================
        # PROCESS EACH MINERAL BAND
        # ====================================================

        for band_index, mineral_name in enumerate(
            mineral_names
        ):

            band = values[
                band_index
            ]


            # -----------------------------------------------
            # DETECTION
            # -----------------------------------------------

            detected = (
                valid_pixel
                & (
                    band
                    >= DETECTION_THRESHOLD
                )
            )


            detected_pixel_count = int(
                detected.sum()
            )


            # -----------------------------------------------
            # COVERAGE FRACTION
            # -----------------------------------------------

            if valid_pixel_count > 0:

                coverage_fraction = (
                    detected_pixel_count
                    / valid_pixel_count
                )

            else:

                coverage_fraction = np.nan


            # -----------------------------------------------
            # DETECTED-PIXEL STATISTICS
            # -----------------------------------------------

            if detected_pixel_count > 0:

                detected_values = band[
                    detected
                ].astype(
                    "float64"
                )


                detected_mean = float(
                    np.mean(
                        detected_values
                    )
                )


                # Population standard deviation.
                detected_sd = float(
                    np.std(
                        detected_values,
                        ddof=0,
                    )
                )


            else:

                # No detected pixels.
                #
                # These values can later be shown as "ND"
                # in manuscript tables.
                detected_mean = np.nan
                detected_sd = np.nan


            # -----------------------------------------------
            # SAVE RESULT
            # -----------------------------------------------

            results.append(
                {
                    "Unit_ID": unit_id,
                    "Geo_Name": unit_name,
                    "Side": side,
                    "Mineral": mineral_name,
                    "Valid_Pixel_Count": (
                        valid_pixel_count
                    ),
                    "Detected_Pixel_Count": (
                        detected_pixel_count
                    ),
                    "Detected_Mean_SMA": (
                        detected_mean
                    ),
                    "Detected_SD_SMA": (
                        detected_sd
                    ),
                    "Coverage_fraction": (
                        coverage_fraction
                    ),
                }
            )


# ============================================================
# BUILD OUTPUT TABLE
# ============================================================

results_table = pd.DataFrame(
    results
)


results_table = (
    results_table
    .sort_values(
        by=[
            "Side",
            "Unit_ID",
            "Mineral",
        ],
        na_position="last",
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# SAVE OUTPUT
# ============================================================

results_table.to_csv(
    OUTPUT_FILE,
    index=False,
)


# ============================================================
# QUALITY-CONTROL SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 70
)


print(
    "GEOLOGICAL-UNIT STATISTICS COMPLETE"
)


print(
    "=" * 70
)


print(
    "\nOutput:"
)

print(
    OUTPUT_FILE
)


print(
    "\nUnique polygons:",
    results_table[
        "Unit_ID"
    ].nunique(),
)


print(
    "Mineral bands:",
    results_table[
        "Mineral"
    ].nunique(),
)


print(
    "Total unit-mineral records:",
    len(
        results_table
    ),
)


print(
    "Detection threshold:",
    DETECTION_THRESHOLD,
)


no_detection_count = int(
    (
        results_table[
            "Detected_Pixel_Count"
        ]
        == 0
    ).sum()
)


print(
    "Unit-mineral combinations with no detection:",
    no_detection_count,
)


print(
    "\nDone."
)
