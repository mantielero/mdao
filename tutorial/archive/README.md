# Historical tutorial prototypes

This folder keeps the original six prototype scripts as a historical archive:

- `fase1_apu.py`, `fase1_jacobiano_doe.py`
- `fase2_apu_mda.py`
- `fase3_cantera_apu.py`
- `fase4_offdesign_apu.py`
- `fase5_mdo_apu.py`

They are not imported by the package or included in the test suite. The
maintained implementation lives in `src/apu_mdao/`, with regression tests in
`tests/` and documentation in the Hugo site under `docs/`.

The old duplicated tutorial Markdown/DOCX/HTML documents and stale plot
screenshots were removed during the migration. See `docs/content/docs/legacy-adr.md`
for the legacy-to-library mapping and architecture decisions.
