<img src="logo/logo.svg" alt="shi-match" width="400">

SHI-match is a Python tool that uses singular value decomposition
to match beta-SUMO and alpha-SOMO for open-shell molecules.

# Installation
SHI-match requires this Python dependency:

- Numpy

You can install NumPy with pip or conda:

```bash
pip install numpy
```

```bash
conda install numpy
```


# Usage
To use SHI-match, first you need to prepare file47 input, which contains SCF matrices.
See documentation at https://jautschbach.github.io/shi-match/ for more information.

Simply run :

```bash
src/shi-match.py <file_47>
```

The output will be saved in :file:`shi_match.log`.
