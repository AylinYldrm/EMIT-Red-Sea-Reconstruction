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

The quality metric is used only to rank overlapping observations.
No minimum-quality threshold is applied.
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

# Repository root.
#
# Expected script location:
# scripts/03_emit_mosaic/build_emit_quality_mosaic.py
PROJECT_DIR = Path(__file__).resolve().parents[2]


# Footprint-masked 13-band abundance composites produced by
# scripts/02_emit_abundance/build_emit_abundance_composites.py
COMPOSITE_DIR = (
    PROJECT_DIR
    / "results"
    / "emit_abundance"
    / "abundance_composite"
)


# Downloaded EMIT products, including corresponding MINUNCERT files.
UNCERTAINTY_DIR = (
    PROJECT_DIR
    / "results"
    / "emit_scene_selection"
    / "selected_downloads"
)


# NASA EMIT utilities.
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


# Output folder.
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


# Study-defined uncertainty reference used by the
# original production workflow.
UNCERTAINTY_REFERENCE = 0.02


# Quality is used only for ranking overlapping observations.
# No minimum quality cutoff is applied.
MINIMUM_ACCEPTABLE_QUALITY = None


# Preserve otherwise valid coverage when a quality value
# is unavailable.
ALLOW_MISSING_QUALITY = True


# Small ranking increment for observations with at least one
# positive mineral abundance value.
#
# This is minor relative to the main quality score and functions
# mainly as a tie-breaker.
POSITIVE_SIGNAL_TIE_BONUS = 1.0e-4


# All 13 bands should be valid within a footprint-masked
# composite pixel.
REQUIRE_ALL_BANDS_VALID = True


# Processing block size.
BLOCK_SIZE = 1024


# ============================================================
# CHECK REQUIRED INPUTS
# ============================================================

if not COMPOSITE_DIR.exists():
    raise FileNotFoundError(
        "Abundance-composite folder was not found:\n"
        f"{COMPOSITE_DIR}"
    )


if not UNCERTAINTY_DIR.exists():
    raise FileNotFoundError(
        "Downloaded EMIT product folder was not found:\n"
        f"{UNCERTAINTY_DIR}"
    )


if not NUBIA_FILE.exists():
    raise FileNotFoundError(
        "Nubia study-area shapefile was not found:\n"
        f"{NUBIA_FILE}"
    )


if not ARABIA_FILE.exists():
    raise FileNotFoundError(
        "Arabia study-area shapefile was not found:\n"
        f"{ARABIA_FILE}"
    )


emit_tools_file = (
    EMIT_TOOLS_DIR
    / "emit_tools.py"
)


if not emit_tools_file.exists():
    raise FileNotFoundError(
        "NASA EMIT emit_tools.py was not found:\n"
        f"{emit_tools_file}"
    )


# ============================================================
# IMPORT NASA EMIT UTILITIES
# ============================================================

sys.path.append(
    str(
        EMIT_TOOLS_DIR
    )
)

import emit_tools as et  # noqa: E402


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def scene_key_from_composite(path):
    """
    Extract scene identifier from an abundance-composite filename.
    """

    name = Path(
        path
    ).name


    name = name.replace(
        "_abundance_composite.tif",
        "",
    )


    return name.replace(
        "EMIT_L2B_MIN_",
        "",
    )


def find_uncertainty_file(composite_path):
    """
    Find the corresponding EMIT MINUNCERT NetCDF file.

    Recursive search is used because Earthaccess may place
    downloaded files inside subdirectories.
    """

    key = scene_key_from_composite(
        composite_path
    )


    expected_name = (
        f"EMIT_L2B_MINUNCERT_{key}.nc"
    )


    matches = list(
        UNCERTAINTY_DIR.rglob(
            expected_name
        )
    )


    if not matches:

        return None


    if len(matches) > 1:

        print(
            "Warning: multiple uncertainty files found for "
            f"{key}; using the first match."
        )


    return matches[0]


def quality_file_for_composite(
    composite_path,
):
    """
    Return output path for a scene quality raster.
    """

    key = scene_key_from_composite(
        composite_path
    )


    return (
        QUALITY_DIR
        / f"quality_{key}.tif"
    )


def bounds_intersect(
    bounds_a,
    bounds_b,
):
    """
    Return True when two raster bounding boxes intersect.
    """

    (
        left_a,
        bottom_a,
        right_a,
        top_a,
    ) = bounds_a


    (
        left_b,
        bottom_b,
        right_b,
        top_b,
    ) = bounds_b


    return not (
        right_a <= left_b
        or right_b <= left_a
        or top_a <= bottom_b
        or top_b <= bottom_a
    )


# ============================================================
# CREATE PIXEL-LEVEL QUALITY RASTER
# ============================================================

def create_quality_raster(
    composite_path,
):
    """
    Create the pixel-level quality raster associated with one
    footprint-masked abundance composite.

    Original production implementation:

    1. Higher Group 1 / Group 2 spectral-fit value is retained.

    2. Lower Group 1 / Group 2 band-depth uncertainty is retained.

    3. Uncertainty is converted to a bounded quality term:

           uncertainty_quality =
               1 - clip(
                   uncertainty / 0.02,
                   0,
                   1
               )

    4. Final ranking score:

           quality =
               0.70 * maximum_fit
               + 0.30 * uncertainty_quality

    This score is used only to rank overlapping observations.
    """

    composite_path = Path(
        composite_path
    )


    uncertainty_file = (
        find_uncertainty_file(
            composite_path
        )
    )


    quality_file = (
        quality_file_for_composite(
            composite_path
        )
    )


    # Reuse an existing quality raster.
    if quality_file.exists():

        return quality_file


    if uncertainty_file is None:

        print(
            "Warning: uncertainty product not found for "
            f"{composite_path.name}"
        )

        return None


    # --------------------------------------------------------
    # Read and orthorectify MINUNCERT product
    # --------------------------------------------------------

    dataset = et.emit_xarray(
        str(
            uncertainty_file
        )
    )


    dataset = et.ortho_xr(
        dataset
    )


    required_variables = [
        "group_1_fit",
        "group_2_fit",
        "group_1_band_depth_unc",
        "group_2_band_depth_unc",
    ]


    missing = [
        variable
        for variable
        in required_variables
        if variable
        not in dataset
    ]


    if missing:

        dataset.close()

        raise ValueError(
            f"{uncertainty_file.name}: "
            f"missing uncertainty variables {missing}"
        )


    # --------------------------------------------------------
    # Read Group 1 and Group 2 fit variables
    # --------------------------------------------------------

    group_1_fit = (
        dataset[
            "group_1_fit"
        ]
        .where(
            dataset[
                "group_1_fit"
            ]
            != NODATA
        )
        .values
        .astype(
            "float32"
        )
    )


    group_2_fit = (
        dataset[
            "group_2_fit"
        ]
        .where(
            dataset[
                "group_2_fit"
            ]
            != NODATA
        )
        .values
        .astype(
            "float32"
        )
    )


    # --------------------------------------------------------
    # Read Group 1 and Group 2 band-depth uncertainty
    # --------------------------------------------------------

    group_1_uncertainty = (
        dataset[
            "group_1_band_depth_unc"
        ]
        .where(
            dataset[
                "group_1_band_depth_unc"
            ]
            != NODATA
        )
        .values
        .astype(
            "float32"
        )
    )


    group_2_uncertainty = (
        dataset[
            "group_2_band_depth_unc"
        ]
        .where(
            dataset[
                "group_2_band_depth_unc"
            ]
            != NODATA
        )
        .values
        .astype(
            "float32"
        )
    )


    # --------------------------------------------------------
    # Combine Group 1 / Group 2 quality information
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Normalize uncertainty
    # --------------------------------------------------------

    uncertainty_quality = (
        1.0
        - np.clip(
            minimum_uncertainty
            / UNCERTAINTY_REFERENCE,
            0.0,
            1.0,
        )
    )


    # --------------------------------------------------------
    # Original 70 / 30 quality-ranking score
    # --------------------------------------------------------

    quality_score = (
        0.70
        * maximum_fit
        + 0.30
        * uncertainty_quality
    )


    # A valid quality value requires both fit and uncertainty.
    valid_quality = (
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
        valid_quality,
        quality_score,
        QUALITY_NODATA,
    ).astype(
        "float32"
    )


    # --------------------------------------------------------
    # Save quality raster using composite grid
    # --------------------------------------------------------

    with rasterio.open(
        composite_path
    ) as source:

        if quality_score.shape != (
            source.height,
            source.width,
        ):

            dataset.close()

            raise ValueError(
                "Quality raster and abundance composite have "
                f"different shapes for {composite_path.name}"
            )


        profile = (
            source.profile.copy()
        )


        profile.update(
            count=1,
            dtype="float32",
            nodata=QUALITY_NODATA,
            compress="lzw",
            tiled=True,
            BIGTIFF="IF_SAFER",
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


# Recursive search is used for flexibility.
composite_files = sorted(
    COMPOSITE_DIR.rglob(
        "*_abundance_composite.tif"
    )
)


if not composite_files:

    raise FileNotFoundError(
        "No abundance composites found in:\n"
        f"{COMPOSITE_DIR}"
    )


print(
    f"Abundance composites found: "
    f"{len(composite_files)}"
)


# ============================================================
# CREATE QUALITY RASTERS
# ============================================================

quality_files = []


for composite_file in composite_files:

    quality_file = (
        create_quality_raster(
            composite_file
        )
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

    output_crs = (
        reference.crs
    )


    (
        resolution_x,
        resolution_y,
    ) = reference.res


    band_count = (
        reference.count
    )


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

nubia = (
    gpd.read_file(
        NUBIA_FILE
    )
    .to_crs(
        output_crs
    )
)


arabia = (
    gpd.read_file(
        ARABIA_FILE
    )
    .to_crs(
        output_crs
    )
)


geometry_series = gpd.GeoSeries(
    pd.concat(
        [
            nubia.geometry,
            arabia.geometry,
        ],
        ignore_index=True,
    ),
    crs=output_crs,
)


try:

    combined_geometry = (
        geometry_series.union_all()
    )

except AttributeError:

    combined_geometry = (
        geometry_series.unary_union
    )


study_geometry = gpd.GeoDataFrame(
    geometry=[
        combined_geometry
    ],
    crs=output_crs,
)


study_geometries = [
    combined_geometry.__geo_interface__
]


(
    left,
    bottom,
    right,
    top,
) = study_geometry.total_bounds


# ============================================================
# ALIGN STUDY AREA EXTENT TO SOURCE PIXEL GRID
# ============================================================

left = (
    np.floor(
        left
        / abs(
            resolution_x
        )
    )
    * abs(
        resolution_x
    )
)


right = (
    np.ceil(
        right
        / abs(
            resolution_x
        )
    )
    * abs(
        resolution_x
    )
)


bottom = (
    np.floor(
        bottom
        / abs(
            resolution_y
        )
    )
    * abs(
        resolution_y
    )
)


top = (
    np.ceil(
        top
        / abs(
            resolution_y
        )
    )
    * abs(
        resolution_y
    )
)


output_width = int(
    np.ceil(
        (
            right
            - left
        )
        / abs(
            resolution_x
        )
    )
)


output_height = int(
    np.ceil(
        (
            top
            - bottom
        )
        / abs(
            resolution_y
        )
    )
)


output_transform = from_origin(
    left,
    top,
    abs(
        resolution_x
    ),
    abs(
        resolution_y
    ),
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
    abs(
        resolution_x
    ),
    abs(
        resolution_y
    ),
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

        if (
            source.crs
            != output_crs
        ):

            bounds = transform_bounds(
                source.crs,
                output_crs,
                *source.bounds,
                densify_pts=21,
            )

        else:

            bounds = (
                source.bounds
            )


    sources.append(
        {
            "scene_id": (
                scene_id
            ),
            "scene_key": (
                scene_key_from_composite(
                    composite_file
                )
            ),
            "composite": (
                str(
                    composite_file
                )
            ),
            "quality": (
                str(
                    quality_file
                )
                if quality_file
                else ""
            ),
            "bounds": (
                tuple(
                    bounds
                )
            ),
        }
    )


pd.DataFrame(
    [
        {
            "scene_id": (
                item[
                    "scene_id"
                ]
            ),
            "scene_key": (
                item[
                    "scene_key"
                ]
            ),
            "composite": (
                item[
                    "composite"
                ]
            ),
            "quality": (
                item[
                    "quality"
                ]
            ),
        }
        for item
        in sources
    ]
).to_csv(
    OUT_SCENE_LOOKUP,
    index=False,
)


# ============================================================
# OUTPUT RASTER PROFILES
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
# PROCESS ONE OUTPUT WINDOW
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


    # Study-area mask for this processing block.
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


    # Main 13-band output.
    output_block = np.full(
        (
            band_count,
            height,
            width,
        ),
        NODATA,
        dtype="float32",
    )


    # Ranking value.
    best_rank = np.full(
        (
            height,
            width,
        ),
        -np.inf,
        dtype="float32",
    )


    # Original unmodified quality score.
    best_quality = np.full(
        (
            height,
            width,
        ),
        QUALITY_NODATA,
        dtype="float32",
    )


    # Source scene identifier.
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
        for source
        in sources
        if bounds_intersect(
            source[
                "bounds"
            ],
            window_bounds_value,
        )
    ]


    # ========================================================
    # EVALUATE EACH OVERLAPPING SCENE
    # ========================================================

    for source_info in (
        candidate_sources
    ):

        composite_path = (
            source_info[
                "composite"
            ]
        )


        quality_path = (
            source_info[
                "quality"
            ]
        )


        # ----------------------------------------------------
        # Read 13-band abundance data on common output grid
        # ----------------------------------------------------

        with rasterio.open(
            composite_path
        ) as source:

            source_nodata = (
                source.nodata
                if source.nodata
                is not None
                else NODATA
            )


            with WarpedVRT(
                source,
                crs=output_crs,
                transform=output_transform,
                width=output_width,
                height=output_height,
                resampling=(
                    Resampling.nearest
                ),
                src_nodata=(
                    source_nodata
                ),
                dst_nodata=(
                    NODATA
                ),
            ) as virtual_source:

                data = (
                    virtual_source.read(
                        window=window,
                        out_dtype="float32",
                    )
                )


        valid_band = (
            np.isfinite(
                data
            )
            & (
                data
                != NODATA
            )
        )


        if REQUIRE_ALL_BANDS_VALID:

            valid_pixel = (
                np.all(
                    valid_band,
                    axis=0,
                )
            )

        else:

            valid_pixel = (
                np.any(
                    valid_band,
                    axis=0,
                )
            )


        if not np.any(
            valid_pixel
            & study_mask
        ):

            continue


        # Positive signal = at least one mineral band > 0.
        positive_signal = (
            np.any(
                valid_band
                & (
                    data
                    > 0
                ),
                axis=0,
            )
        )


        # ----------------------------------------------------
        # Read pixel-level quality raster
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
                    resampling=(
                        Resampling.nearest
                    ),
                    src_nodata=(
                        QUALITY_NODATA
                    ),
                    dst_nodata=(
                        QUALITY_NODATA
                    ),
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


        # No cutoff is currently used, but this is retained
        # to reproduce the original implementation.
        if (
            MINIMUM_ACCEPTABLE_QUALITY
            is not None
        ):

            valid_quality &= (
                quality
                >= MINIMUM_ACCEPTABLE_QUALITY
            )


        # Missing quality receives a lower ranking value,
        # but otherwise valid EMIT coverage can still be used.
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


        # ----------------------------------------------------
        # SMALL POSITIVE-SIGNAL RANKING BONUS
        # ----------------------------------------------------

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


        # Replace only where the current observation has
        # a higher ranking value than the existing winner.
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
            # All 13 mineral bands are copied from the same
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


            # Store the original quality score rather than
            # the positive-signal-adjusted ranking value.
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


    # ========================================================
    # COVERAGE STATUS
    # ========================================================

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


    # 1 = inside study area, but no valid EMIT composite
    #
    # 2 = valid EMIT coverage, all 13 abundance values = 0
    status[
        covered
        & ~positive_final
    ] = 2


    # 3 = valid EMIT coverage with at least one positive band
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


    # Preserve mineral band descriptions.
    for (
        band_number,
        description,
    ) in enumerate(
        band_descriptions,
        start=1,
    ):

        if description:

            mosaic_destination.set_band_description(
                band_number,
                description,
            )


    # Describe coverage status classes.
    status_destination.update_tags(
        STATUS_0="outside study area",
        STATUS_1="inside study area but no valid composite pixel",
        STATUS_2="valid EMIT coverage, all 13 abundance bands zero",
        STATUS_3="valid EMIT coverage, positive abundance in at least one band",
    )


    # --------------------------------------------------------
    # Process mosaic in blocks
    # --------------------------------------------------------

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


            # Update status summary.
            (
                values,
                counts,
            ) = np.unique(
                status,
                return_counts=True,
            )


            for (
                value,
                count,
            ) in zip(
                values,
                counts,
            ):

                status_counts[
                    int(
                        value
                    )
                ] += int(
                    count
                )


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
            "status_value": (
                value
            ),
            "meaning": (
                status_meaning[
                    value
                ]
            ),
            "pixel_count": (
                count
            ),
        }
        for (
            value,
            count,
        )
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
