# Contributing

1. Create a virtualenv and `make install`.
2. Regenerate data with `make data`.
3. Run the analysis with `make run` and the tests with `make test`.

Please keep the samplers dependency-light (NumPy/SciPy only) so the
from-scratch MCMC stays readable.
