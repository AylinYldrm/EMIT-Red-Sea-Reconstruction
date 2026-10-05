"""
Select a practical subset of EMIT acquisitions for the regional study area.

Workflow
--------
1. Query candidate EMIT scenes intersecting the study area.
2. Exclude scenes with more than 30% cloud cover.
3. Divide the study area into a regular geographic decision grid.
4. Determine which candidate scenes sufficiently cover each grid cell.
5. Within each grid cell, prefer:
       1. lower cloud cover
       2. greater spatial coverage
       3. lower solar zenith angle
6. Collect the unique scenes selected across all grid cells.

This is a scene-level preselection step only.

Selected scenes may still overlap spatially. Those overlaps are resolved
later during construction of the final regional mosaic using a separate
pixel-level fit- and uncertainty-based quality metric.
"""

from pathlib import Path

import earthaccess
import geopandas as gpd
import numpy as np
import pandas as pd

from shapely.geometry import box


# ============================================================
# USER SETTINGS
# ============================================================

NUBIA_FILE = Path("path/to/nubia.shp")
ARABIA_FILE = Path("path/to/arabia.shp")

OUTPUT_DIR = Path("results/emit_scene_selection")

SEARCH_START = "2022-01-01"
SEARCH_END = "2026-12-31"

MAX_CLOUD_COVER = 30.0

# Geographic decision grid used for regional scene preselection.
GRID_SIZE_DEGREES = 0.10

# Minimum fraction of an individual grid cell that must be
# covered by a candidate scene.
MIN_GRID_COVERAGE = 0.50


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def make_decision_grid(study_geometry, cell_size):
    """
    Build a regular geographic grid over the study-area extent.
    """

    minx, miny, maxx, maxy = study_geometry.bounds

    cells = []
    cell_id = 1

    y = miny

    while y < maxy:

        x = minx

        while x < maxx:

            cell = box(
                x,
                y,
                min(
                    x + cell_size,
                    maxx,
                ),
                min(
                    y + cell_size,
                    maxy,
                ),
            )

            if cell.intersects(
                study_geometry
            ):

                cells.append(
                    {
                        "cell_id": cell_id,
                        "geometry": cell,
                    }
                )

                cell_id += 1

            x += cell_size

        y += cell_size

    return gpd.GeoDataFrame(
        cells,
        crs="EPSG:4326",
    )


def get_attribute(
    granule,
    possible_names,
    default=np.nan,
):
    """
    Retrieve the first available metadata value from a granule.
    """

    for name in possible_names:

        try:
            value = granule[name]

            if value is not None:
                return value

        except Exception:
            pass

    return default


def granule_to_record(granule):
    """
    Convert an earthaccess granule into a table record.
    """

    geometry = None

    try:
        geometry = granule.geometry
    except Exception:
        pass

    if geometry is None:

        try:

            spatial = granule[
                "umm"
            ][
                "SpatialExtent"
            ]

            geometry = spatial

        except Exception:

            return None

    granule_id = get_attribute(
        granule,
        [
            "producer_granule_id",
            "title",
            "granule_ur",
        ],
        default=str(granule),
    )

    cloud_cover = get_attribute(
        granule,
        [
            "cloud_cover",
            "cloudCover",
        ],
    )

    solar_zenith = get_attribute(
        granule,
        [
            "solar_zenith_angle",
            "solarZenithAngle",
        ],
    )

    return {
        "granule_id": granule_id,
        "cloud_cover": cloud_cover,
        "solar_zenith_angle": solar_zenith,
        "geometry": geometry,
        "earthaccess_result": granule,
    }


# ============================================================
# STUDY AREA
# ============================================================

nubia = gpd.read_file(
    NUBIA_FILE
).to_crs(
    "EPSG:4326"
)

arabia = gpd.read_file(
    ARABIA_FILE
).to_crs(
    "EPSG:4326"
)

study_geometry = (
    pd.concat(
        [
            nubia.geometry,
            arabia.geometry,
        ],
        ignore_index=True,
    )
    .union_all()
)

study_bounds = (
    study_geometry.bounds
)


# ============================================================
# NASA EARTHDATA LOGIN
# ============================================================

earthaccess.login(
    strategy="interactive"
)


# ============================================================
# SEARCH EMIT L2B MINERAL PRODUCTS
# ============================================================

results = (
    earthaccess.search_data(
        short_name="EMITL2BMIN",
        version="001",
        provider="LPCLOUD",
        bounding_box=study_bounds,
        temporal=(
            SEARCH_START,
            SEARCH_END,
        ),
    )
)

print(
    "Candidate granules returned:",
    len(results),
)


# ============================================================
# BUILD CANDIDATE SCENE TABLE
# ============================================================

records = []

for granule in results:

    record = granule_to_record(
        granule
    )

    if record is not None:
        records.append(
            record
        )

candidate_scenes = gpd.GeoDataFrame(
    records,
    crs="EPSG:4326",
)


# ============================================================
# CLOUD SCREENING
# ============================================================

candidate_scenes[
    "cloud_cover"
] = pd.to_numeric(
    candidate_scenes[
        "cloud_cover"
    ],
    errors="coerce",
)

candidate_scenes[
    "solar_zenith_angle"
] = pd.to_numeric(
    candidate_scenes[
        "solar_zenith_angle"
    ],
    errors="coerce",
)

candidate_scenes = (
    candidate_scenes[
        candidate_scenes[
            "cloud_cover"
        ]
        <= MAX_CLOUD_COVER
    ]
    .copy()
)

print(
    "Scenes after cloud screening:",
    len(candidate_scenes),
)


# ============================================================
# BUILD DECISION GRID
# ============================================================

decision_grid = make_decision_grid(
    study_geometry,
    GRID_SIZE_DEGREES,
)


# ============================================================
# CALCULATE SCENE COVERAGE FOR EACH GRID CELL
# ============================================================

# Project to a metric CRS for area calculations.
candidate_metric = (
    candidate_scenes.to_crs(
        "EPSG:3857"
    )
)

grid_metric = (
    decision_grid.to_crs(
        "EPSG:3857"
    )
)

ranking_rows = []


for _, cell in grid_metric.iterrows():

    cell_geometry = (
        cell.geometry
    )

    cell_area = (
        cell_geometry.area
    )

    for scene_index, scene in candidate_metric.iterrows():

        if not scene.geometry.intersects(
            cell_geometry
        ):
            continue

        intersection = (
            scene.geometry.intersection(
                cell_geometry
            )
        )

        coverage_fraction = (
            intersection.area
            / cell_area
            if cell_area > 0
            else 0.0
        )

        if (
            coverage_fraction
            < MIN_GRID_COVERAGE
        ):
            continue

        ranking_rows.append(
            {
                "cell_id": cell[
                    "cell_id"
                ],
                "scene_index": scene_index,
                "granule_id": scene[
                    "granule_id"
                ],
                "cloud_cover": scene[
                    "cloud_cover"
                ],
                "coverage_fraction": coverage_fraction,
                "solar_zenith_angle": scene[
                    "solar_zenith_angle"
                ],
            }
        )


ranking_table = pd.DataFrame(
    ranking_rows
)


if ranking_table.empty:

    raise RuntimeError(
        "No scenes satisfied the grid-cell coverage requirement."
    )


# ============================================================
# SELECT PREFERRED SCENE FOR EACH GRID CELL
# ============================================================

# Ranking order follows the manuscript:
# 1. lower cloud cover
# 2. greater coverage
# 3. lower solar zenith angle

ranking_table = ranking_table.sort_values(
    by=[
        "cell_id",
        "cloud_cover",
        "coverage_fraction",
        "solar_zenith_angle",
    ],
    ascending=[
        True,
        True,
        False,
        True,
    ],
)


best_per_cell = (
    ranking_table
    .groupby(
        "cell_id",
        as_index=False,
    )
    .first()
)


# ============================================================
# COLLECT UNIQUE SELECTED SCENES
# ============================================================

selected_scene_indices = (
    best_per_cell[
        "scene_index"
    ]
    .drop_duplicates()
    .tolist()
)

selected_scenes = (
    candidate_scenes.loc[
        selected_scene_indices
    ]
    .copy()
)


# ============================================================
# SAVE RESULTS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


candidate_output = (
    OUTPUT_DIR
    / "candidate_scenes_cloud30.gpkg"
)

grid_output = (
    OUTPUT_DIR
    / "decision_grid.gpkg"
)

best_cell_output = (
    OUTPUT_DIR
    / "best_scene_per_grid_cell.csv"
)

selected_output = (
    OUTPUT_DIR
    / "selected_emit_scenes.csv"
)


candidate_scenes.drop(
    columns=[
        "earthaccess_result"
    ],
    errors="ignore",
).to_file(
    candidate_output,
    driver="GPKG",
)


decision_grid.to_file(
    grid_output,
    driver="GPKG",
)


best_per_cell.to_csv(
    best_cell_output,
    index=False,
)


selected_scenes[
    [
        "granule_id",
        "cloud_cover",
        "solar_zenith_angle",
    ]
].to_csv(
    selected_output,
    index=False,
)


print(
    "\nScene selection complete."
)

print(
    "Candidate scenes:",
    len(candidate_scenes),
)

print(
    "Selected unique scenes:",
    len(selected_scenes),
)

print(
    "Selected-scene list:",
    selected_output,
)
