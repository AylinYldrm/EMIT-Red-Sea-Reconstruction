"""
Build 13-band EMIT mineral-abundance composites.

Workflow
--------
1. Read selected EMIT Level-2B Mineral Identification products.
2. Orthorectify each scene using the NASA EMIT utility functions.
3. Convert the original EMIT mineral grouping matrix to 13 output minerals.
4. Preserve the original valid EMIT retrieval footprint.
5. Keep valid zero-abundance pixels inside the footprint.
6. Set pixels outside the valid retrieval footprint to NoData.
7. Save one 13-band Float32 GeoTIFF for each EMIT scene.
8. Save diagnostic masks describing valid coverage and mineral detections.

This script requires the NASA EMIT `emit_tools.py` utilities and the
EMIT mineral grouping matrix.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr
import rioxarray
import rasterio


# ============================================================
# USER SETTINGS
# ============================================================

# Repository root.
#
# This script is located at:
# scripts/02_emit_abundance/build_emit_abundance_composites.py
#
# Therefore parents[2] resolves to the repository root.
PROJECT_DIR = Path(__file__).resolve().parents[2]


# Selected EMIT Level-2B products downloaded by:
# scripts/01_emit_scene_selection/select_emit_scenes.py
SCENE_DIR = (
    PROJECT_DIR
    / "results"
    / "emit_scene_selection"
    / "selected_downloads"
)


# NASA EMIT mineral grouping matrix.
MINERAL_GROUPING_CSV = (
    PROJECT_DIR
    / "external"
    / "mineral_grouping_matrix_20230503.csv"
)


# Folder containing NASA EMIT emit_tools.py.
EMIT_TOOLS_DIR = (
    PROJECT_DIR
    / "external"
    / "emit_tools"
)


# Output folder.
OUTPUT_DIR = (
    PROJECT_DIR
    / "results"
    / "emit_abundance"
)


# EMIT fill / NoData value.
NODATA = -9999.0

# NoData value for uint8 diagnostic masks.
MASK_NODATA = 255


# Set to None to process every selected scene.
#
# For testing, this can temporarily be changed to an integer,
# for example:
#
# TEST_N = 2
#
TEST_N = None


# ============================================================
# CHECK REQUIRED EXTERNAL FILES
# ============================================================

if not SCENE_DIR.exists():
    raise FileNotFoundError(
        "Selected EMIT download folder was not found:\n"
        f"{SCENE_DIR}\n\n"
        "Run the scene-selection/download workflow first or "
        "update SCENE_DIR."
    )


if not MINERAL_GROUPING_CSV.exists():
    raise FileNotFoundError(
        "NASA EMIT mineral grouping matrix was not found:\n"
        f"{MINERAL_GROUPING_CSV}"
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
# OUTPUT MINERALS
# ============================================================

# The NASA EMIT grouping matrix supplies the original 10 output
# mineral classes.
#
# Three additional mineral bands used in this study are added
# programmatically using specific EMIT library records.

CUSTOM_MINERALS = [
    {
        "band_name": "Chrysotile",
        "records": {
            1146,
            1152,
            1158,
        },
        "group": 2,
    },
    {
        "band_name": "Cronstedtite",
        "records": {
            1440,
        },
        "group": 2,
    },
    {
        "band_name": "Magnetite",
        "records": {
            2940,
        },
        "group": 1,
    },
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def replace_fill_values_with_nan(dataset):
    """
    Replace EMIT -9999 fill values with NaN.

    This is performed before constructing the valid-retrieval
    footprint so that fill values are not interpreted as valid
    observations.
    """

    for variable in dataset.data_vars:

        if np.issubdtype(
            dataset[
                variable
            ].dtype,
            np.number,
        ):

            dataset[
                variable
            ] = dataset[
                variable
            ].where(
                dataset[
                    variable
                ]
                != NODATA
            )

    return dataset


def build_valid_footprint(dataset):
    """
    Construct the original EMIT valid-retrieval footprint.

    A pixel is considered within the valid footprint when at
    least one Group 1 / Group 2 mineral-ID or band-depth
    variable contains a valid value.

    Importantly, this footprint does not require a positive
    mineral abundance. Therefore pixels inside the original
    EMIT retrieval footprint remain valid even when all output
    mineral-abundance values equal zero.
    """

    footprint_variables = [
        "group_1_band_depth",
        "group_2_band_depth",
        "group_1_mineral_id",
        "group_2_mineral_id",
    ]


    available = [
        name
        for name
        in footprint_variables
        if name
        in dataset
    ]


    if not available:

        raise ValueError(
            "No EMIT variables were available to construct "
            "the valid-retrieval footprint."
        )


    shape = (
        dataset[
            available[0]
        ].shape
    )


    valid_footprint = np.zeros(
        shape,
        dtype=bool,
    )


    for variable in available:

        values = (
            dataset[
                variable
            ].values
        )


        if values.shape == shape:

            valid_footprint |= (
                np.isfinite(
                    values
                )
            )


    return valid_footprint


def add_custom_minerals(
    grouping_table,
    mineral_names,
):
    """
    Add Chrysotile, Cronstedtite, and Magnetite to the
    original EMIT 10-mineral grouping matrix.
    """

    record_numbers = pd.to_numeric(
        grouping_table[
            "Record"
        ],
        errors="coerce",
    )


    group_numbers = pd.to_numeric(
        grouping_table[
            "Group"
        ],
        errors="coerce",
    )


    for mineral in CUSTOM_MINERALS:

        name = (
            mineral[
                "band_name"
            ]
        )


        grouping_table[
            name
        ] = np.nan


        mask = (
            record_numbers.isin(
                mineral[
                    "records"
                ]
            )
            & (
                group_numbers
                == mineral[
                    "group"
                ]
            )
        )


        grouping_table.loc[
            mask,
            name,
        ] = 1.0


        selected_count = int(
            mask.sum()
        )


        if selected_count == 0:

            raise ValueError(
                f"No grouping-matrix records were found for "
                f"custom mineral '{name}'."
            )


        print(
            f"{name}: "
            f"{selected_count} reference record(s)"
        )


        mineral_names.append(
            name
        )


    return (
        grouping_table,
        mineral_names,
    )


def safe_band_name(name):
    """
    Create a filesystem-safe mineral name.
    """

    return (
        str(
            name
        )
        .replace(
            " ",
            "_",
        )
        .replace(
            "+",
            "_",
        )
        .replace(
            "/",
            "_",
        )
    )


def save_mask(
    mask,
    template,
    output_file,
):
    """
    Save a uint8 diagnostic mask.
    """

    data_array = xr.DataArray(
        mask.astype(
            "uint8"
        ),
        coords=template.coords,
        dims=template.dims,
    )


    data_array.rio.write_nodata(
        MASK_NODATA,
        encoded=True,
        inplace=True,
    )


    data_array.rio.to_raster(
        output_file,
        driver="GTiff",
        compress="lzw",
        tiled=True,
    )


def save_composite(
    abundance,
    template,
    mineral_names,
    output_file,
):
    """
    Save a 13-band Float32 GeoTIFF.
    """

    safe_names = [
        safe_band_name(
            name
        )
        for name
        in mineral_names
    ]


    layers = []


    for index, name in enumerate(
        safe_names
    ):

        layer = xr.DataArray(
            abundance[
                :,
                :,
                index,
            ],
            coords=template.coords,
            dims=template.dims,
            name=name,
        )


        layers.append(
            layer
        )


    output = xr.concat(
        layers,
        dim="band",
    )


    output = (
        output.assign_coords(
            band=np.arange(
                1,
                len(
                    mineral_names
                )
                + 1,
            )
        )
    )


    # Convert NaN outside the valid EMIT footprint
    # to the explicit raster NoData value.
    data = np.nan_to_num(
        output.values,
        nan=NODATA,
    ).astype(
        "float32"
    )


    output.data = data


    output.rio.write_nodata(
        NODATA,
        encoded=True,
        inplace=True,
    )


    output.rio.to_raster(
        output_file,
        driver="GTiff",
        compress="lzw",
        tiled=True,
        BIGTIFF="IF_SAFER",
    )


    # Write readable mineral names to raster bands.
    with rasterio.open(
        output_file,
        "r+",
    ) as dataset:

        for (
            band_number,
            mineral_name,
        ) in enumerate(
            mineral_names,
            start=1,
        ):

            dataset.set_band_description(
                band_number,
                mineral_name,
            )


# ============================================================
# READ MINERAL GROUPING MATRIX
# ============================================================

grouping_full = pd.read_csv(
    MINERAL_GROUPING_CSV
)


# Metadata plus the original 10 EMIT mineral columns.
grouping = (
    grouping_full
    .iloc[
        :,
        :17,
    ]
    .copy()
)


mineral_names = list(
    grouping.columns[
        7:17
    ]
)


print(
    "\nOriginal EMIT mineral bands:"
)

for index, name in enumerate(
    mineral_names,
    start=1,
):

    print(
        f"{index:02d}: {name}"
    )


# Add the three study-specific mineral bands.
grouping, mineral_names = (
    add_custom_minerals(
        grouping,
        mineral_names,
    )
)


if len(
    mineral_names
) != 13:

    raise ValueError(
        "Expected 13 output mineral bands, "
        f"found {len(mineral_names)}."
    )


print(
    "\nFinal output mineral bands:"
)

for index, name in enumerate(
    mineral_names,
    start=1,
):

    print(
        f"{index:02d}: {name}"
    )


# ============================================================
# SAVE OUTPUT BAND LIST
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


band_list_file = (
    OUTPUT_DIR
    / "composite_band_names.csv"
)


pd.DataFrame(
    {
        "band_number": np.arange(
            1,
            len(
                mineral_names
            )
            + 1,
        ),
        "band_name": (
            mineral_names
        ),
    }
).to_csv(
    band_list_file,
    index=False,
)


# ============================================================
# PROCESS ONE EMIT SCENE
# ============================================================

def process_scene(
    scene_file,
):
    """
    Process one EMIT L2B Mineral Identification scene.
    """

    print(
        "\n"
        + "=" * 70
    )

    print(
        f"Processing: {scene_file.name}"
    )


    # --------------------------------------------------------
    # Open and orthorectify EMIT L2B mineral product
    # --------------------------------------------------------

    dataset = et.emit_xarray(
        str(
            scene_file
        )
    )


    dataset = et.ortho_xr(
        dataset
    )


    required_variables = [
        "group_1_mineral_id",
        "group_1_band_depth",
        "group_2_mineral_id",
        "group_2_band_depth",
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
            f"{scene_file.name}: "
            f"missing variables {missing}"
        )


    # --------------------------------------------------------
    # Replace EMIT fill values
    # --------------------------------------------------------

    dataset = (
        replace_fill_values_with_nan(
            dataset
        )
    )


    template = dataset[
        "group_1_band_depth"
    ]


    rows, columns = (
        template.shape
    )


    # --------------------------------------------------------
    # Original EMIT valid footprint
    # --------------------------------------------------------

    valid_footprint = (
        build_valid_footprint(
            dataset
        )
    )


    # --------------------------------------------------------
    # Build 13 mineral-abundance layers
    # --------------------------------------------------------

    abundance = np.zeros(
        (
            rows,
            columns,
            len(
                mineral_names
            ),
        ),
        dtype=np.float32,
    )


    for (
        mineral_number,
        mineral_name,
    ) in enumerate(
        mineral_names
    ):

        weights = pd.to_numeric(
            grouping[
                mineral_name
            ],
            errors="coerce",
        )


        active_rows = grouping[
            weights.notna()
            & (
                weights
                != 0
            )
        ]


        for _, row in (
            active_rows
            .iterrows()
        ):

            group = int(
                float(
                    row[
                        "Group"
                    ]
                )
            )


            mineral_index = int(
                float(
                    row[
                        "Index"
                    ]
                )
            )


            weight = float(
                row[
                    mineral_name
                ]
            )


            # EMIT grouping matrices may use -1
            # to indicate a full weight.
            if weight == -1:

                weight = 1.0


            mineral_id = dataset[
                f"group_{group}_mineral_id"
            ].values


            band_depth = dataset[
                f"group_{group}_band_depth"
            ].values


            match = (
                mineral_id
                == mineral_index
            )


            addition = np.where(
                match
                & np.isfinite(
                    band_depth
                ),
                band_depth
                * weight,
                0.0,
            )


            abundance[
                :,
                :,
                mineral_number,
            ] += (
                addition.astype(
                    np.float32
                )
            )


    # --------------------------------------------------------
    # Preserve valid zero versus NoData
    # --------------------------------------------------------

    # Pixels outside the original EMIT retrieval footprint
    # are NoData.
    abundance[
        ~valid_footprint,
        :
    ] = np.nan


    # Pixels inside the retrieval footprint remain valid
    # even when all 13 mineral values equal zero.
    positive_signal = np.any(
        np.isfinite(
            abundance
        )
        & (
            abundance
            > 0
        ),
        axis=-1,
    )


    zero_inside_footprint = (
        valid_footprint
        & ~positive_signal
    )


    # --------------------------------------------------------
    # Scene diagnostics
    # --------------------------------------------------------

    valid_count = int(
        valid_footprint.sum()
    )


    positive_count = int(
        (
            valid_footprint
            & positive_signal
        ).sum()
    )


    zero_count = int(
        zero_inside_footprint.sum()
    )


    print(
        f"Valid footprint pixels: {valid_count}"
    )

    print(
        f"Positive-signal pixels: {positive_count}"
    )

    print(
        f"Valid zero-abundance pixels: {zero_count}"
    )


    # --------------------------------------------------------
    # Output folders
    # --------------------------------------------------------

    granule_id = dataset.attrs.get(
        "granule_id",
        scene_file.stem,
    )


    composite_dir = (
        OUTPUT_DIR
        / "abundance_composite"
    )


    footprint_dir = (
        OUTPUT_DIR
        / "valid_footprint"
    )


    positive_dir = (
        OUTPUT_DIR
        / "positive_signal_mask"
    )


    zero_dir = (
        OUTPUT_DIR
        / "zero_inside_footprint_mask"
    )


    for folder in [
        composite_dir,
        footprint_dir,
        positive_dir,
        zero_dir,
    ]:

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )


    # --------------------------------------------------------
    # Save 13-band abundance composite
    # --------------------------------------------------------

    composite_file = (
        composite_dir
        / (
            f"{granule_id}"
            "_abundance_composite.tif"
        )
    )


    save_composite(
        abundance,
        template,
        mineral_names,
        composite_file,
    )


    # --------------------------------------------------------
    # Save valid-retrieval footprint
    # --------------------------------------------------------

    save_mask(
        valid_footprint,
        template,
        footprint_dir
        / (
            f"{granule_id}"
            "_valid_footprint.tif"
        ),
    )


    # --------------------------------------------------------
    # Save positive-signal mask
    # --------------------------------------------------------

    save_mask(
        positive_signal,
        template,
        positive_dir
        / (
            f"{granule_id}"
            "_positive_signal_mask.tif"
        ),
    )


    # --------------------------------------------------------
    # Save valid-zero mask
    # --------------------------------------------------------

    save_mask(
        zero_inside_footprint,
        template,
        zero_dir
        / (
            f"{granule_id}"
            "_zero_inside_footprint_mask.tif"
        ),
    )


    print(
        f"Saved: {composite_file}"
    )


    dataset.close()


# ============================================================
# RUN ALL SELECTED SCENES
# ============================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # Recursive search is used because Earthaccess may place
    # downloaded products inside subdirectories.
    scene_files = sorted(
        SCENE_DIR.rglob(
            "EMIT_L2B_MIN_*.nc"
        )
    )


    # Do not accidentally process uncertainty products here.
    scene_files = [
        file
        for file
        in scene_files
        if "MINUNCERT"
        not in file.name
    ]


    if TEST_N is not None:

        scene_files = (
            scene_files[
                :TEST_N
            ]
        )


    if not scene_files:

        raise FileNotFoundError(
            "No EMIT L2B Mineral Identification "
            "files were found in:\n"
            f"{SCENE_DIR}"
        )


    print(
        "=" * 70
    )

    print(
        "EMIT 13-band abundance processing"
    )

    print(
        "=" * 70
    )


    print(
        f"\nInput folder:\n{SCENE_DIR}"
    )


    print(
        f"\nScenes to process: "
        f"{len(scene_files)}"
    )


    print(
        f"Output minerals: "
        f"{len(mineral_names)}"
    )


    print(
        "\nMineral bands:"
    )


    for (
        index,
        mineral,
    ) in enumerate(
        mineral_names,
        start=1,
    ):

        print(
            f"{index:02d}: "
            f"{mineral}"
        )


    print(
        "\nProcessing scenes..."
    )


    for scene_file in scene_files:

        process_scene(
            scene_file
        )


    print(
        "\n"
        + "=" * 70
    )

    print(
        "EMIT abundance processing complete."
    )

    print(
        f"Outputs:\n{OUTPUT_DIR}"
    )

    print(
        "=" * 70
    )
