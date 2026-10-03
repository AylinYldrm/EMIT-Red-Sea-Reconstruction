# External Dependencies

## NASA EMIT Utilities

The EMIT abundance and mosaic-processing scripts use the `emit_tools.py`
utilities for reading and orthorectifying NASA EMIT Level-2B products.

The scripts expect `emit_tools.py` to be available locally. Its location
is specified in the processing scripts using the `EMIT_TOOLS_DIR` setting.

Example:

```python
EMIT_TOOLS_DIR = Path("path/to/emit_tools")
