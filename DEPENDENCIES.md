## NASA EMIT Utilities

The EMIT abundance and mosaic-processing scripts use `emit_tools.py`
for reading and orthorectifying NASA EMIT Level-2B products.

The scripts expect `emit_tools.py` to be available locally. Its location
is specified in the processing scripts using the `EMIT_TOOLS_DIR` setting.

Example:

`EMIT_TOOLS_DIR = Path("path/to/emit_tools")`

The EMIT utilities are available through NASA's EMIT Data Resources
repository:

https://github.com/nasa/EMIT-Data-Resources

## Python Dependencies

The required Python packages are listed in the root-level
`requirements.txt` file.

They can be installed with:

`pip install -r requirements.txt`

## Additional EMIT Input

The abundance-processing workflow also requires the EMIT mineral grouping
matrix used to construct the 13-band mineral-abundance composites.

Its path is specified in:

`scripts/02_emit_abundance/build_emit_abundance_composites.py`

Large EMIT source files and derived raster products are not distributed
directly through this GitHub repository.
