# Librarian

## My ideal WAM2layers

A lending library for moisture results. There is one kind of thing: a **record**. Raw data, a region, forcing,
a tracking result and a figure are all records. An operation takes records and returns a record.

Each record is a **box**: ordinary CF-netCDF or PNG, plus one readable `recipe.json`. It holds the operation and its
version, all settings with units, checksums of the inputs, licence, authors and environment.
Operation, settings and inputs give the identifier. Ask twice, and you get the same box.

- A reviewer gives the PNG from a paper to `wam2layers repeat`. It fetches the inputs, computes again, and says "same, within 1e-6" or shows where not.
- A student in 2036 opens the box with only xarray, and understands every variable.
- `wam2layers cite map.png` gives the methods paragraph and all references, including ERA5.
- `wam2layers deposit` makes a folder ready for Zenodo or 4TU.

Why (read in the files): outputs in `tests/test_data/verify_output` say `source: UNKNOWN`, and their config
points to a temporary folder. `region_rhine.nc`, a mask, calls itself "Total precipitation" in metres. Two of the three forcing
files there have no global attributes. `main` and `trailblaze` give different results, but both write version 3.3.1.

## What I gladly sacrifice

- `output_data` as a folder that runs overwrite, and hand-picked names.
- Restart by editing dates in a config: continuing a run is a record that names its parent.
- Live OPeNDAP forcing without checksums.
- Passing any xarray dataset straight into tracking: first register it, with origin and licence.
- Old YAML files: converted once.
- Anonymous code: with uncommitted changes, results are marked "draft" and can't be deposited.
- Several engines with different answers.
- Speed: checksums cost time.

## What must be true of the package

1. **One door for files.** Only one module reads or writes. The model step imports no file, clock, environment or global setting.
2. **Everything that changes numbers is in the identifier**, and nothing else. Another setting changes the identifier; another folder doesn't.
3. **Operations have their own version.** Changed numbers with an unchanged version fail the tests.
4. **One vocabulary.** Names, units, meanings and references are declared once, for metadata, documentation and citation. An undeclared variable can't be written.
5. **Boxes outlive the package.** They open with xarray and a text editor, without local paths; large inputs are an address and checksum.

## What my script must show

- Track Rhine rain from raw ERA5; draw its sources.
- Delete the original data. A new process repeats the result from the box alone.
- The figure leads back to the same record.
- With plain xarray, the water adds up: tagged rain = sources + still in the air + left + unexplained.
- The same request gives the same identifier; another `vertical_mixing` gives another.
- **It fails** if one changed byte in an input goes unnoticed, if a local path leaks into the recipe, or if "repeat" returns a stored copy.
