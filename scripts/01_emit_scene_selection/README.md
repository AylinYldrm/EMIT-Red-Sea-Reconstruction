# EMIT Scene Selection

This step identifies a practical subset of EMIT acquisitions for the
large regional study area before mineral-abundance processing.

Candidate scenes are screened using scene-level metadata. Scenes with
more than 30% cloud cover are excluded, and overlapping acquisitions are
preferentially retained based on lower cloud cover, greater spatial
coverage, and lower solar zenith angle.

This is a scene-level preselection step only. Selected scenes may still
overlap spatially.

Those overlaps are resolved later during regional mosaicking, where
observations are compared independently at the pixel level using the
EMIT fit- and uncertainty-based quality metric.

## Required Study-Area Inputs

The scene-selection script requires polygon boundaries for the Nubian and
Arabian portions of the study area.

These files are not distributed with this repository. Update the following
paths in `select_emit_scenes.py` to point to local copies:

`NUBIA_FILE`

`ARABIA_FILE`
