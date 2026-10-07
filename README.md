# EMIT Red Sea Reconstruction

Code and computational workflows supporting the study:

**“EMIT’s Hyperspectral Imaging Unlocks Red Sea Rift Reconstruction”**

This repository contains code and computational workflows used to evaluate Red Sea plate reconstructions by integrating Landsat 8 imagery, Copernicus DEM data, regional geological mapping, published plate-rotation parameters, and NASA EMIT hyperspectral mineral products.

## Study Overview

The study evaluates geological correlations between the Arabian and Nubian Shields and tests published Red Sea reconstruction models using complementary structural, lithologic, topographic, and hyperspectral-mineralogical constraints.

This repository focuses primarily on the EMIT processing and spectral-mineralogical analysis components of the study.

The main computational components included in this repository are:

- processing of EMIT Level-2B mineral products;
- generation of 13-band spectral-mineral abundance datasets;
- construction of a quality-ranked regional EMIT mineral mosaic;
- extraction of mineral-abundance statistics from geological units;
- spectral-mineralogical comparison of proposed conjugate units using BCcomp, BCfrac, and Jaccard similarity measures.

## EMIT Workflow

```text
EMIT Level-2B mineral products
        ↓
scene selection
        ↓
13-mineral abundance composites
        ↓
valid-footprint masking
        ↓
quality-ranked regional mosaic
        ↓
geological polygon extraction
        ↓
mineral-abundance statistics
        ↓
BCcomp / BCfrac / Jaccard similarity
```

## Data Sources

The primary datasets used in the associated study are available from the following official sources:

- **Landsat 8 Operational Land Imager (OLI)**
  - [U.S. Geological Survey (USGS) Landsat Data Access](https://www.usgs.gov/landsat-missions/landsat-data-access)
  - [USGS EarthExplorer](https://earthexplorer.usgs.gov/)

- **Copernicus DEM GLO-30**
  - [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM)

- **NASA EMIT Level-2B Mineral Identification and Band Depth products (EMITL2BMIN)**
  - [NASA LP DAAC](https://lpdaac.usgs.gov/)
  - [NASA Earthdata Search](https://search.earthdata.nasa.gov/)

Regional geological maps and structural datasets were obtained from the published sources cited in the associated manuscript.

Large source datasets and regional raster products are not redistributed through this repository.

## Interactive Reconstruction Web Map

The reconstructed raster mosaics and geological datasets can be explored through the interactive web map developed for this study:

https://www.esrs.wmich.edu/webmap/Pre-RedSeaReconstruction/

The web map provides a visual interface for examining the reconstructed datasets used in the Red Sea analysis.

## Citation

If you use code or workflows from this repository, please cite the associated manuscript and the archived software release.

The manuscript citation will be added after publication.

A versioned software citation and DOI will be added when the repository is archived through a research software repository such as Zenodo.

## Repository Status

This repository is currently undergoing organization and quality control prior to public release.
