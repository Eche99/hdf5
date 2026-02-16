# hdf5_mat73_reader

Small C++ library for reading MATLAB v7.3 (`.mat`) files through HDF5.

## Features

- Open MAT v7.3 files.
- List top-level variables and metadata (`MATLAB_class`, dimensions, empty/complex flags).
- Read numeric datasets as raw typed buffers.
- Convert numeric datasets to `std::vector<double>`.
- Read common char arrays (`uint8` and UTF-16 `uint16`) as UTF-8 strings.
- Decode nested MATLAB v7.3 values (`cell`, `struct`, numeric, char, logical) via object references.
- Export decoded values as JSON via `hdf5_dump_json`.

## Build

```bash
cmake -S . -B build
cmake --build build
```

## Test

```bash
ctest --test-dir build --output-on-failure
```

## Git Basics

```bash
# Initialize repo (if needed)
git init

# Check what changed
git status

# Stage all tracked/untracked source changes
git add .

# Commit
git commit -m "Describe your change"

# View commit history
git log --oneline --decorate --graph -n 20

# Pull latest changes
git pull

# Push current branch
git push
```

## Example

```bash
./hdf5_list_variables /path/to/file.mat
./hdf5_dump_value /path/to/file.mat myVariable
./hdf5_dump_json /path/to/file.mat myVariable > myVariable.json
```

## Notes

- Structs are exposed as field-wise arrays:
  - `structFieldNames[i]` is field name
  - `structFieldValues[i]` is flattened field data aligned to the struct dimensions
- Cell arrays are returned as flattened `cellElements`, aligned to `dimensions`.
- Complex numbers, sparse matrices, and MATLAB objects are not fully decoded yet.
