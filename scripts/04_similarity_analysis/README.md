# Similarity Analysis

This folder contains the scripts used to extract EMIT-derived mineral-abundance
statistics from geological polygons and calculate cross-rift spectral-mineralogical
similarity.

## Workflow

```text
Final 13-band EMIT mosaic
        ↓
extract_geological_unit_statistics.py
        ↓
geological_unit_mineral_statistics.csv
        ↓
calculate_geological_unit_similarity.py
        ↓
BCcomp / BCfrac / Jaccard
