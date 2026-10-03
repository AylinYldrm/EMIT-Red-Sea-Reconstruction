"""
Build the regional quality-ranked, coverage-first EMIT mineral mosaic.

Workflow
--------
1. Read footprint-masked 13-band EMIT abundance composites.
2. Read the corresponding EMIT L2B uncertainty products.
3. Derive a pixel-level quality raster from spectral-fit and
   band-depth-uncertainty variables.
4. Align all observations to a common output grid using nearest-neighbor
   resampling.
5. Where scenes overlap, retain the complete 13-band mineral vector from
   the observation with the highest quality rank.
6. Do not average or blend overlapping scenes.
7. Preserve valid zero-abundance pixels.
8. Save the final 13-band mosaic together with coverage, source-scene,
   and quality diagnostic rasters.

The quality metric is used to rank overlapping observations rather than
to impose a minimum-quality exclusion threshold.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import (
    Window,
    bounds as window_bounds,
    transform as window_transform,
)
from rasterio.features import geometry_mask
from rasterio.warp import transform_bounds


# ============================================================
# USER SETTINGS
# ============================================================

PROJECT_DIR = Path("path/to/project")

# Footprint-masked 13-band abundance composites.
COMPOSITE_DIR = (
    PROJECT_DIR
    / "results"
    / "emit_abundance"
    / "abundance_composite"
)

# Corresponding EMIT L2B uncertainty files.
UNCERTAINTY_DIR = (
    PROJECT_DIR
    / "data"
    / "emit_selected"
)

# Folder containing emit_tools.py.
EMIT_TOOLS_DIR = (
    PROJECT_DIR
    / "external"
    / "emit_tools"
)

# Study-area polygons.
NUBIA_FILE = (
    PROJECT_DIR
    / "data"
    / "study_area"
    / "nubia.shp"
)

ARABIA_FILE = (
    PROJECT_DIR
    / "data"
    / "study_area"
    / "arabia.shp"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "results"
    / "emit_mosaic"
)

QUALITY_DIR = (
    OUTPUT_DIR
    / "quality_rasters"
)

# Main outputs.
OUT_MOSAIC = (
    OUTPUT_DIR
    / "EMIT_13band_quality_coveragefirst.tif"
)

OUT_STATUS = (
    OUTPUT_DIR
    / "EMIT_coverage_status_mask.tif"
)

OUT_SCENE_ID = (
    OUTPUT_DIR
    / "EMIT_best_scene_id.tif"
)

OUT_QUALITY = (
    OUTPUT_DIR
    / "EMIT_best_quality_score.tif"
)

OUT_SCENE_LOOKUP = (
    OUTPUT_DIR
    / "scene_id_lookup.csv"
)

OUT_SUMMARY = (
    OUTPUT_DIR
    / "mosaic_status_summary.csv"
)


# ============================================================
# PROCESSING SETTINGS
# ============================================================

NODATA = -9999.0
QUALITY_NODATA = -9999.0

# Reference uncertainty used by the production workflow.
UNCERTAINTY_REFERENCE = 0.02

# Quality is used only for ranking overlaps.
MINIMUM_ACCEPTABLE_QUALITY = None

# Preserve valid coverage even when a quality value is unavailable.
ALLOW_MISSING_QUALITY = True

# Small increment used only when competing observations have
# effectively equivalent quality rank.
POSITIVE_SIGNAL_TIE_BONUS = 1.0e-4

# All 13 bands must represent a valid composite pixel.
REQUIRE_ALL_BANDS_VALID = True

BLOCK_SIZE = 1024


# ============================================================
# IMPORT EMIT UTILITIES
# ============================================================

sys.path.append(
    str(EMIT_TOOLS_DIR)
)

import emit_tools as et  # noqa: E402


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def scene_key_from_composite(path):
    """Extract scene identifier from abundance-composite filename."""

    name = Path(path).name

    name = name.replace(
        "_abundance_composite.tif",
        "",
    )

    return name.replace(
        "EMIT_L2B_MIN_",
        "",
    )


def uncertainty_file_for_composite(composite_path):
    """Return corresponding EMIT MINUNCERT NetCDF path."""

    key = scene_key_from_composite(
        composite_path
    )

    return (
        UNCERTAINTY_DIR
        / f"EMIT_L2B_MINUNCERT_{key}.nc"
    )


def quality_file_for_composite(composite_path):
    """Return output path for a scene quality raster."""

    key = scene_key_from_composite(
        composite_path
    )

    return (
        QUALITY_DIR
        / f"quality_{key}.tif"
    )


def bounds_intersect(bounds_a, bounds_b):
    """Return True when two raster bounding boxes intersect."""

    left_a, bottom_a, right_a, top_a = bounds_a
    left_b, bottom_b, right_b, top_b = bounds_b

    return not (
        right_a <= left_b
        or right_b <= left_a
        or top_a <= bottom_b
        or top_b <= bottom_a
    )


# ============================================================
# QUALITY-SCORE RASTER
# ============================================================

def create_quality_raster(composite_path):
    """
    Create the pixel-level quality raster associated with one
    footprint-masked abundance composite.

    The production workflow combines:
    - the higher Group 1/Group 2 spectral-fit value, and
    - the lower Group 1/Group 2 band-depth uncertainty.

    The score is used only to rank overlapping observations.
    """

    composite_path = Path(
        composite_path
    )

    uncertainty_file = (
        uncertainty_file_for_composite(
            composite_path
        )
    )

    quality_file = (
        quality_file_for_composite(
            composite_path
        )
    )

    if quality_file.exists():
        return quality_file

    if not uncertainty_file.exists():

        print(
            "Warning: uncertainty product not found for "
            f"{composite_path.name}"
        )

        return None

    dataset = et.emit_xarray(
        str(uncertainty_file)
    )

    dataset = et.ortho_xr(
        dataset
    )

    required = [
        "group_1_fit",
        "group_2_fit",
        "group_1_band_depth_unc",
        "group_2_band_depth_unc",
    ]

    missing = [
        variable
        for variable in required
        if variable not in dataset
    ]

    if missing:
        raise ValueError(
            f"Missing uncertainty variables: {missing}"
        )

    group_1_fit = dataset[
        "group_1_fit"
    ].where(
        dataset["group_1_fit"] != NODATA
    ).values.astype(
        "float32"
    )

    group_2_fit = dataset[
        "group_2_fit"
    ].where(
        dataset["group_2_fit"] != NODATA
    ).values.astype(
        "float32"
    )

    group_1_uncertainty = dataset[
        "group_1_band_depth_unc"
    ].where(
        dataset[
            "group_1_band_depth_unc"
        ] != NODATA
    ).values.astype(
        "float32"
    )

    group_2_uncertainty = dataset[
        "group_2_band_depth_unc"
    ].where(
        dataset[
            "group_2_band_depth_unc"
        ] != NODATA
    ).values.astype(
        "float32"
    )

    with np.errstate(
        all="ignore"
    ):

        maximum_fit = np.nanmax(
            np.stack(
                [
                    group_1_fit,
                    group_2_fit,
                ]
            ),
            axis=0,
        )

        minimum_uncertainty = np.nanmin(
            np.stack(
                [
                    group_1_uncertainty,
                    group_2_uncertainty,
                ]
            ),
            axis=0,
        )

    uncertainty_quality = (
        1.0
        - np.clip(
            minimum_uncertainty
            / UNCERTAINTY_REFERENCE,
            0,
            1,
        )
    )

    # This reproduces the production implementation.
    quality_score = (
        0.70 * maximum_fit
        + 0.30 * uncertainty_quality
    )

    valid = (
        np.isfinite(
            quality_score
        )
        & np.isfinite(
            maximum_fit
        )
        & np.isfinite(
            minimum_uncertainty
        )
    )

    quality_score = np.where(
        valid,
        quality_score,
        QUALITY_NODATA,
    ).astype(
        "float32"
    )

    with rasterio.open(
        composite_path
    ) as source:

        profile = source.profile.copy()

        profile.update(
            count=1,
            dtype="float32",
            nodata=QUALITY_NODATA,
            compress="lzw",
            tiled=True,
            BIGTIFF="IF_SAFER",
        )

        if quality_score.shape != (
            source.height,
            source.width,
        ):
            raise ValueError(
                "Quality raster and abundance composite "
                f"have different shapes for {composite_path.name}"
            )

        with rasterio.open(
            quality_file,
            "w",
            **profile,
        ) as destination:

            destination.write(
                quality_score,
                1,
            )

    dataset.close()

    return quality_file


# ============================================================
# DISCOVER INPUT COMPOSITES
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

QUALITY_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

composite_files = sorted(
    COMPOSITE_DIR.glob(
        "*_abundance_composite.tif"
    )
)

if not composite_files:
    raise FileNotFoundError(
        f"No abundance composites found in {COMPOSITE_DIR}"
    )


# ============================================================
# CREATE QUALITY RASTERS
# ============================================================

quality_files = []

for composite_file in composite_files:

    quality_file = create_quality_raster(
        composite_file
    )

    quality_files.append(
        quality_file
    )


# ============================================================
# DEFINE COMMON OUTPUT GRID
# ============================================================

with rasterio.open(
    composite_files[0]
) as reference:

    output_crs = reference.crs

    resolution_x, resolution_y = (
        reference.res
    )

    band_count = reference.count

    band_descriptions = list(
        reference.descriptions
    )

if band_count != 13:

    raise ValueError(
        f"Expected 13 bands, found {band_count}"
    )


# ============================================================
# STUDY AREA
# ============================================================

nubia = gpd.read_file(
    NUBIA_FILE
).to_crs(
    output_crs
)

arabia = gpd.read_file(
    ARABIA_FILE
).to_crs(
    output_crs
)

combined_geometry = gpd.GeoSeries(
    pd.concat(
        [
            nubia.geometry,
            arabia.geometry,
        ],
        ignore_index=True,
    ),
    crs=output_crs,
).union_all()

study_geometry = gpd.GeoDataFrame(
    geometry=[
        combined_geometry
    ],
    crs=output_crs,
)

study_geometries = [
    combined_geometry.__geo_interface__
]

left, bottom, right, top = (
    study_geometry.total_bounds
)

# Align extent to the source pixel grid.
left = (
    np.floor(
        left
        / abs(resolution_x)
    )
    * abs(resolution_x)
)

right = (
    np.ceil(
        right
        / abs(resolution_x)
    )
    * abs(resolution_x)
)

bottom = (
    np.floor(
        bottom
        / abs(resolution_y)
    )
    * abs(resolution_y)
)

top = (
    np.ceil(
        top
        / abs(resolution_y)
    )
    * abs(resolution_y)
)

output_width = int(
    np.ceil(
        (right - left)
        / abs(resolution_x)
    )
)

output_height = int(
    np.ceil(
        (top - bottom)
        / abs(resolution_y)
    )
)

output_transform = from_origin(
    left,
    top,
    abs(resolution_x),
    abs(resolution_y),
)

print(
    "Output grid:",
    output_width,
    "x",
    output_height,
)

print(
    "CRS:",
    output_crs,
)

print(
    "Resolution:",
    abs(resolution_x),
    abs(resolution_y),
)


# ============================================================
# SOURCE INVENTORY
# ============================================================

sources = []

for scene_id, (
    composite_file,
    quality_file,
) in enumerate(
    zip(
        composite_files,
        quality_files,
    ),
    start=1,
):

    with rasterio.open(
        composite_file
    ) as source:

        if source.crs != output_crs:

            bounds = transform_bounds(
                source.crs,
                output_crs,
                *source.bounds,
                densify_pts=21,
            )

        else:

            bounds = source.bounds

    sources.append(
        {
            "scene_id": scene_id,
            "scene_key": scene_key_from_composite(
                composite_file
            ),
            "composite": str(
                composite_file
            ),
            "quality": (
                str(quality_file)
                if quality_file
                else ""
            ),
            "bounds": tuple(
                bounds
            ),
        }
    )


pd.DataFrame(
    [
        {
            "scene_id": item["scene_id"],
            "scene_key": item["scene_key"],
            "composite": item["composite"],
            "quality": item["quality"],
        }
        for item in sources
    ]
).to_csv(
    OUT_SCENE_LOOKUP,
    index=False,
)


# ============================================================
# OUTPUT PROFILES
# ============================================================

main_profile = {
    "driver": "GTiff",
    "height": output_height,
    "width": output_width,
    "count": band_count,
    "dtype": "float32",
    "crs": output_crs,
    "transform": output_transform,
    "nodata": NODATA,
    "compress": "lzw",
    "tiled": True,
    "BIGTIFF": "YES",
}

status_profile = (
    main_profile.copy()
)

status_profile.update(
    count=1,
    dtype="uint8",
    nodata=0,
    BIGTIFF="IF_SAFER",
)

scene_profile = (
    main_profile.copy()
)

scene_profile.update(
    count=1,
    dtype="int32",
    nodata=-1,
    BIGTIFF="IF_SAFER",
)

quality_profile = (
    main_profile.copy()
)

quality_profile.update(
    count=1,
    dtype="float32",
    nodata=QUALITY_NODATA,
    BIGTIFF="IF_SAFER",
)


# ============================================================
# MOSAIC ONE OUTPUT WINDOW
# ============================================================

def process_window(
    window,
):

    window_bounds_value = (
        window_bounds(
            window,
            output_transform,
        )
    )

    window_transform_value = (
        window_transform(
            window,
            output_transform,
        )
    )

    height = int(
        window.height
    )

    width = int(
        window.width
    )

    study_mask = geometry_mask(
        study_geometries,
        out_shape=(
            height,
            width,
        ),
        transform=(
            window_transform_value
        ),
        invert=True,
    )

    output_block = np.full(
        (
            band_count,
            height,
            width,
        ),
        NODATA,
        dtype="float32",
    )

    best_rank = np.full(
        (
            height,
            width,
        ),
        -np.inf,
        dtype="float32",
    )

    best_quality = np.full(
        (
            height,
            width,
        ),
        QUALITY_NODATA,
        dtype="float32",
    )

    best_scene_id = np.full(
        (
            height,
            width,
        ),
        -1,
        dtype="int32",
    )

    candidate_sources = [
        source
        for source in sources
        if bounds_intersect(
            source["bounds"],
            window_bounds_value,
        )
    ]

    for source_info in candidate_sources:

        composite_path = (
            source_info["composite"]
        )

        quality_path = (
            source_info["quality"]
        )

        # ----------------------------------------------------
        # Read 13-band abundance data on common output grid
        # ----------------------------------------------------

        with rasterio.open(
            composite_path
        ) as source:

            source_nodata = (
                source.nodata
                if source.nodata is not None
                else NODATA
            )

            with WarpedVRT(
                source,
                crs=output_crs,
                transform=output_transform,
                width=output_width,
                height=output_height,
                resampling=Resampling.nearest,
                src_nodata=source_nodata,
                dst_nodata=NODATA,
            ) as virtual_source:

                data = virtual_source.read(
                    window=window,
                    out_dtype="float32",
                )

        valid_band = (
            np.isfinite(data)
            & (data != NODATA)
        )

        if REQUIRE_ALL_BANDS_VALID:

            valid_pixel = np.all(
                valid_band,
                axis=0,
            )

        else:

            valid_pixel = np.any(
                valid_band,
                axis=0,
            )

        if not np.any(
            valid_pixel
            & study_mask
        ):
            continue

        positive_signal = np.any(
            valid_band
            & (data > 0),
            axis=0,
        )

        # ----------------------------------------------------
        # Read quality raster
        # ----------------------------------------------------

        if (
            quality_path
            and Path(
                quality_path
            ).exists()
        ):

            with rasterio.open(
                quality_path
            ) as quality_source:

                with WarpedVRT(
                    quality_source,
                    crs=output_crs,
                    transform=output_transform,
                    width=output_width,
                    height=output_height,
                    resampling=Resampling.nearest,
                    src_nodata=QUALITY_NODATA,
                    dst_nodata=QUALITY_NODATA,
                ) as virtual_quality:

                    quality = (
                        virtual_quality.read(
                            1,
                            window=window,
                            out_dtype="float32",
                        )
                    )

        else:

            quality = np.full(
                (
                    height,
                    width,
                ),
                QUALITY_NODATA,
                dtype="float32",
            )

        valid_quality = (
            np.isfinite(
                quality
            )
            & (
                quality
                != QUALITY_NODATA
            )
        )

        if (
            MINIMUM_ACCEPTABLE_QUALITY
            is not None
        ):

            valid_quality &= (
                quality
                >= MINIMUM_ACCEPTABLE_QUALITY
            )

        # Missing quality receives a lower rank but does not
        # automatically remove otherwise valid EMIT coverage.
        quality_rank = np.where(
            valid_quality,
            quality,
            -1.0,
        ).astype(
            "float32"
        )

        if ALLOW_MISSING_QUALITY:

            can_use = (
                study_mask
                & valid_pixel
            )

        else:

            can_use = (
                study_mask
                & valid_pixel
                & valid_quality
            )

        # Small bonus acts only as a tie-breaker.
        rank = (
            quality_rank
            + np.where(
                positive_signal,
                POSITIVE_SIGNAL_TIE_BONUS,
                0.0,
            ).astype(
                "float32"
            )
        )

        replace = (
            can_use
            & (
                rank
                > best_rank
            )
        )

        if np.any(
            replace
        ):

            # IMPORTANT:
            # all 13 mineral bands are copied from the same
            # selected EMIT acquisition.
            output_block[
                :,
                replace,
            ] = data[
                :,
                replace,
            ]

            best_rank[
                replace
            ] = rank[
                replace
            ]

            best_quality[
                replace
            ] = np.where(
                valid_quality,
                quality,
                QUALITY_NODATA,
            )[
                replace
            ]

            best_scene_id[
                replace
            ] = source_info[
                "scene_id"
            ]

    # --------------------------------------------------------
    # Coverage-status classification
    # --------------------------------------------------------

    output_block[
        :,
        ~study_mask,
    ] = NODATA

    best_quality[
        ~study_mask
    ] = QUALITY_NODATA

    best_scene_id[
        ~study_mask
    ] = -1

    covered = (
        study_mask
        & (
            best_scene_id
            > 0
        )
    )

    positive_final = np.any(
        (
            output_block
            != NODATA
        )
        & np.isfinite(
            output_block
        )
        & (
            output_block
            > 0
        ),
        axis=0,
    )

    status = np.zeros(
        (
            height,
            width,
        ),
        dtype="uint8",
    )

    # 0 = outside study area
    status[
        study_mask
    ] = 1

    # 1 = inside study area, no valid EMIT composite
    # 2 = valid EMIT coverage, all 13 abundance values zero
    status[
        covered
        & ~positive_final
    ] = 2

    # 3 = valid coverage with at least one positive abundance
    status[
        covered
        & positive_final
    ] = 3

    return (
        output_block,
        status,
        best_scene_id,
        best_quality,
    )


# ============================================================
# RUN MOSAIC
# ============================================================

status_counts = {
    0: 0,
    1: 0,
    2: 0,
    3: 0,
}

with rasterio.open(
    OUT_MOSAIC,
    "w",
    **main_profile,
) as mosaic_destination, rasterio.open(
    OUT_STATUS,
    "w",
    **status_profile,
) as status_destination, rasterio.open(
    OUT_SCENE_ID,
    "w",
    **scene_profile,
) as scene_destination, rasterio.open(
    OUT_QUALITY,
    "w",
    **quality_profile,
) as quality_destination:

    for band_number, description in enumerate(
        band_descriptions,
        start=1,
    ):

        if description:

            mosaic_destination.set_band_description(
                band_number,
                description,
            )

    status_destination.update_tags(
        STATUS_0="outside study area",
        STATUS_1="inside study area but no valid composite pixel",
        STATUS_2="valid EMIT coverage, all 13 abundance bands zero",
        STATUS_3="valid EMIT coverage, positive abundance in at least one band",
    )

    for row_offset in range(
        0,
        output_height,
        BLOCK_SIZE,
    ):

        for column_offset in range(
            0,
            output_width,
            BLOCK_SIZE,
        ):

            block_height = min(
                BLOCK_SIZE,
                output_height
                - row_offset,
            )

            block_width = min(
                BLOCK_SIZE,
                output_width
                - column_offset,
            )

            window = Window(
                column_offset,
                row_offset,
                block_width,
                block_height,
            )

            (
                output_block,
                status,
                best_scene,
                best_quality,
            ) = process_window(
                window
            )

            mosaic_destination.write(
                output_block,
                window=window,
            )

            status_destination.write(
                status,
                1,
                window=window,
            )

            scene_destination.write(
                best_scene,
                1,
                window=window,
            )

            quality_destination.write(
                best_quality,
                1,
                window=window,
            )

            values, counts = (
                np.unique(
                    status,
                    return_counts=True,
                )
            )

            for value, count in zip(
                values,
                counts,
            ):

                status_counts[
                    int(value)
                ] += int(count)


# ============================================================
# SAVE COVERAGE SUMMARY
# ============================================================

status_meaning = {
    0: "outside_study_area",
    1: "inside_no_valid_composite_pixel",
    2: "covered_all_13_bands_zero_abundance",
    3: "covered_positive_abundance_signal",
}

summary = pd.DataFrame(
    [
        {
            "status_value": value,
            "meaning": status_meaning[
                value
            ],
            "pixel_count": count,
        }
        for value, count
        in status_counts.items()
    ]
)

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)


# ============================================================
# COMPLETE
# ============================================================

print(
    "\nEMIT mosaic complete."
)

print(
    "13-band mosaic:",
    OUT_MOSAIC,
)

print(
    "Coverage status:",
    OUT_STATUS,
)

print(
    "Selected scene IDs:",
    OUT_SCENE_ID,
)

print(
    "Selected quality:",
    OUT_QUALITY,
)

print(
    "Scene lookup:",
    OUT_SCENE_LOOKUP,
)

print(
    "Coverage summary:",
    OUT_SUMMARY,
)
