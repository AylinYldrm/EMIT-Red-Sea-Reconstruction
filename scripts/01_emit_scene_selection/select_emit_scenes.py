"""
Select and optionally download EMIT Level-2B mineral scenes
for the regional Red Sea study area.

Workflow
--------
1. Read the Arabian and Nubian study-area polygons.
2. Search NASA Earthdata for EMIT Level-2B Mineral Identification scenes.
3. Exclude scenes with more than 30% cloud cover.
4. Build a 0.10-degree decision grid over the study area.
5. Require candidate scenes to cover at least 50% of a grid cell.
6. For each grid cell, prefer:
       1. lower cloud cover
       2. greater spatial coverage
       3. lower solar zenith angle
7. Collect the unique selected scenes.
8. Save the selection tables and optionally download the selected products.

This is a scene-level preselection step only. Selected scenes may still
overlap spatially. Those overlaps are resolved later during construction
of the final mosaic using a separate pixel-level quality metric.
"""

from pathlib import Path

import earthaccess
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shapely.geometry import box, Polygon


# ============================================================
# USER SETTINGS
# ============================================================

NUBIA_FILE = Path("data/study_area/nubia.shp")
ARABIA_FILE = Path("data/study_area/arabia.shp")

OUTPUT_DIR = Path("results/emit_scene_selection")

GRID_SIZE_DEGREES = 0.10

MAX_CLOUD_COVER = 30.0

MIN_GRID_COVERAGE = 0.50

SEARCH_START = "2022-01-01"
SEARCH_END = "2026-12-31"

# Set to True when you want to download the selected scenes.
DOWNLOAD_SELECTED = False


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_cloud(umm):
    """Return scene-level cloud cover from UMM metadata."""

    if "CloudCover" in umm:
        return float(umm["CloudCover"])

    return np.nan


def get_solar_zenith(umm):
    """Return scene-level solar zenith angle from UMM metadata."""

    for attribute in umm.get("AdditionalAttributes", []):

        name = (
            attribute
            .get("Name", "")
            .lower()
            .replace("_", " ")
        )

        if (
            "solar zenith" in name
            or "sun zenith" in name
        ):

            values = attribute.get(
                "Values",
                [],
            )

            if values:
                return float(
                    values[0]
                )

    return np.nan


def get_geometry(umm):
    """Construct scene geometry from UMM metadata."""

    geometry = (
        umm[
            "SpatialExtent"
        ][
            "HorizontalSpatialDomain"
        ][
            "Geometry"
        ]
    )

    if "GPolygons" in geometry:

        points = (
            geometry[
                "GPolygons"
            ][0][
                "Boundary"
            ][
                "Points"
            ]
        )

        coordinates = [
            (
                point["Longitude"],
                point["Latitude"],
            )
            for point in points
        ]

        if (
            coordinates[0]
            != coordinates[-1]
        ):
            coordinates.append(
                coordinates[0]
            )

        return Polygon(
            coordinates
        )

    if "BoundingRectangles" in geometry:

        bounds = (
            geometry[
                "BoundingRectangles"
            ][0]
        )

        return box(
            bounds[
                "WestBoundingCoordinate"
            ],
            bounds[
                "SouthBoundingCoordinate"
            ],
            bounds[
                "EastBoundingCoordinate"
            ],
            bounds[
                "NorthBoundingCoordinate"
            ],
        )

    return None


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# READ STUDY AREA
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

all_geometry = pd.concat(
    [
        nubia.geometry,
        arabia.geometry,
    ],
    ignore_index=True,
)

try:

    study_geometry = gpd.GeoSeries(
        all_geometry,
        crs="EPSG:4326",
    ).union_all()

except AttributeError:

    study_geometry = gpd.GeoSeries(
        all_geometry,
        crs="EPSG:4326",
    ).unary_union


study_area = gpd.GeoDataFrame(
    {
        "name": [
            "arabia_nubia"
        ]
    },
    geometry=[
        study_geometry
    ],
    crs="EPSG:4326",
)

bounding_box = tuple(
    study_area.total_bounds
)

print(
    "Search bounding box:",
    bounding_box,
)


# ============================================================
# NASA EARTHDATA LOGIN
# ============================================================

earthaccess.login(
    strategy="interactive"
)


# ============================================================
# SEARCH EMIT CANDIDATE SCENES
# ============================================================

query = (
    earthaccess.DataGranules()
    .short_name(
        "EMITL2BMIN"
    )
    .version(
        "001"
    )
    .provider(
        "LPCLOUD"
    )
    .bounding_box(
        *bounding_box
    )
    .temporal(
        SEARCH_START,
        SEARCH_END,
    )
    .cloud_cover(
        max_cover=MAX_CLOUD_COVER
    )
)

number_of_results = (
    query.hits()
)

print(
    f"Found {number_of_results} candidate granules "
    f"with cloud <= {MAX_CLOUD_COVER}%"
)

results = query.get(
    number_of_results
)


# ============================================================
# BUILD SCENE TABLE
# ============================================================

rows = []

# Keep the original Earthaccess result object associated with
# each granule so the selected scenes can later be downloaded.
result_by_granule = {}


for result in results:

    umm = result["umm"]

    granule = umm.get(
        "GranuleUR",
        "unknown",
    )

    geometry = get_geometry(
        umm
    )

    if geometry is None:
        continue

    rows.append(
        {
            "granule": granule,
            "cloud": get_cloud(
                umm
            ),
            "solar_zenith": (
                get_solar_zenith(
                    umm
                )
            ),
            "start_time": (
                umm
                .get(
                    "TemporalExtent",
                    {},
                )
                .get(
                    "RangeDateTime",
                    {},
                )
                .get(
                    "BeginningDateTime"
                )
            ),
            "geometry": geometry,
        }
    )

    result_by_granule[
        granule
    ] = result


scenes = gpd.GeoDataFrame(
    rows,
    geometry="geometry",
    crs="EPSG:4326",
)


# Keep only scenes intersecting the actual study polygons.
scenes = scenes[
    scenes.intersects(
        study_geometry
    )
].copy()


print(
    "Usable scenes intersecting study area:",
    len(scenes),
)

print(
    "Solar zenith missing:",
    scenes[
        "solar_zenith"
    ].isna().sum(),
    "/",
    len(scenes),
)


# ============================================================
# BUILD 0.10-DEGREE DECISION GRID
# ============================================================

xmin, ymin, xmax, ymax = (
    bounding_box
)

cells = []


for x in np.arange(
    xmin,
    xmax,
    GRID_SIZE_DEGREES,
):

    for y in np.arange(
        ymin,
        ymax,
        GRID_SIZE_DEGREES,
    ):

        cell = box(
            x,
            y,
            min(
                x
                + GRID_SIZE_DEGREES,
                xmax,
            ),
            min(
                y
                + GRID_SIZE_DEGREES,
                ymax,
            ),
        )

        if cell.intersects(
            study_geometry
        ):

            cells.append(
                {
                    "cell_id": (
                        f"{x:.3f}_{y:.3f}"
                    ),
                    "geometry": (
                        cell.intersection(
                            study_geometry
                        )
                    ),
                }
            )


grid = gpd.GeoDataFrame(
    cells,
    geometry="geometry",
    crs="EPSG:4326",
)


print(
    "Decision grid cells:",
    len(grid),
)


# ============================================================
# MATCH SCENES TO GRID CELLS
# ============================================================

# Use a projected CRS for area calculations.
grid_metric = grid.to_crs(
    "EPSG:3857"
)

scenes_metric = scenes.to_crs(
    "EPSG:3857"
)


pairs = gpd.sjoin(
    grid_metric,
    scenes_metric,
    how="inner",
    predicate="intersects",
)


scene_geometries = (
    scenes_metric
    .geometry
    .reindex(
        pairs[
            "index_right"
        ]
    )
    .to_numpy()
)


pairs[
    "coverage_frac"
] = [
    (
        cell.intersection(
            scene
        ).area
        / cell.area
    )
    for cell, scene
    in zip(
        pairs.geometry.to_numpy(),
        scene_geometries,
    )
]


# Keep scenes that cover at least 50% of the grid cell.
pairs = pairs[
    pairs[
        "coverage_frac"
    ]
    >= MIN_GRID_COVERAGE
].copy()


print(
    "Valid grid-scene pairs after "
    f"{MIN_GRID_COVERAGE * 100:.0f}% coverage filter:",
    len(pairs),
)


# ============================================================
# SELECT PREFERRED SCENE FOR EACH GRID CELL
# ============================================================

# Selection order follows the manuscript:
#
# 1. lower scene-level cloud cover
# 2. greater spatial coverage
# 3. lower solar zenith angle
#
# No weighted score is used here.

pairs[
    "cloud"
] = pd.to_numeric(
    pairs[
        "cloud"
    ],
    errors="coerce",
)

pairs[
    "solar_zenith"
] = pd.to_numeric(
    pairs[
        "solar_zenith"
    ],
    errors="coerce",
)


# Missing values are placed last during sorting.
best = (
    pairs
    .sort_values(
        by=[
            "cell_id",
            "cloud",
            "coverage_frac",
            "solar_zenith",
        ],
        ascending=[
            True,
            True,
            False,
            True,
        ],
        na_position="last",
    )
    .groupby(
        "cell_id",
        as_index=False,
    )
    .first()
)


best_gdf = gpd.GeoDataFrame(
    best,
    geometry="geometry",
    crs="EPSG:3857",
).to_crs(
    "EPSG:4326"
)


# A scene may be selected for many grid cells.
# Download each selected granule only once.
selected_granules = sorted(
    best_gdf[
        "granule"
    ].dropna().unique()
)


# ============================================================
# SAVE SCENE-SELECTION OUTPUTS
# ============================================================

scenes.to_file(
    OUTPUT_DIR
    / "candidate_scenes_cloud30.gpkg",
    driver="GPKG",
)


best_gdf.to_file(
    OUTPUT_DIR
    / "best_scene_per_grid_cell.gpkg",
    driver="GPKG",
)


pd.DataFrame(
    {
        "granule": (
            selected_granules
        )
    }
).to_csv(
    OUTPUT_DIR
    / "selected_granules_to_download.csv",
    index=False,
)


# ============================================================
# CHECK REGIONAL COVERAGE
# ============================================================

covered_ids = set(
    best_gdf[
        "cell_id"
    ]
)

all_ids = set(
    grid[
        "cell_id"
    ]
)

uncovered_ids = (
    all_ids
    - covered_ids
)


uncovered = grid[
    grid[
        "cell_id"
    ].isin(
        uncovered_ids
    )
]


uncovered.to_file(
    OUTPUT_DIR
    / "uncovered_grid_cells.gpkg",
    driver="GPKG",
)


print(
    "\nCovered grid cells:",
    len(covered_ids),
    "/",
    len(grid),
)

print(
    "Uncovered grid cells:",
    len(uncovered_ids),
)

print(
    "Selected unique scenes:",
    len(selected_granules),
)


# ============================================================
# PLOT SELECTION MAP
# ============================================================

ax = best_gdf.plot(
    column="cloud",
    legend=True,
    figsize=(
        10,
        10,
    ),
    edgecolor="none",
)


study_area.boundary.plot(
    ax=ax,
    linewidth=1.5,
)


scenes.boundary.plot(
    ax=ax,
    linewidth=0.25,
    alpha=0.25,
)


plt.title(
    "EMIT Scene Preselection"
)

plt.xlabel(
    "Longitude"
)

plt.ylabel(
    "Latitude"
)

plt.grid(
    True
)

plt.show()


# ============================================================
# OPTIONAL DOWNLOAD OF SELECTED SCENES
# ============================================================

if DOWNLOAD_SELECTED:

    selected_results = [
        result_by_granule[
            granule
        ]
        for granule
        in selected_granules
        if granule
        in result_by_granule
    ]


    download_directory = (
        OUTPUT_DIR
        / "selected_downloads"
    )


    download_directory.mkdir(
        parents=True,
        exist_ok=True,
    )


    downloaded_files = (
        earthaccess.download(
            selected_results,
            local_path=str(
                download_directory
            ),
        )
    )


    print(
        f"Downloaded {len(downloaded_files)} files."
    )

    print(
        "Download folder:",
        download_directory,
    )


print(
    "\nEMIT scene selection complete."
)
