Ising strip numerical archive, Ising-data.zip
From a fresh extraction, run sha256sum -c SHA256SUMS and bash replay.sh.
The replay uses saved transfer records. It regenerates all Letter and Supplemental
figures, generated TeX tables and the threshold CSV files including convergence
margins. Expected.sha256 checks the output against the submission build.
The cap1 pilot and the critical1 indexing failures are retained. The final cap
analysis uses cap2 through cap4 and aniso1 and aniso2. Auxiliary historical checks
in the original scripts use current_grid1, slab_test1 and exact_gate1. The registry
includes the broader project history. Only the subset needed here is bundled.
response_tables.py includes only the shared loading and formatting functions.
Replay environment: Linux, Python 3.11, numpy 2.4.4, scipy 1.17.0, mpmath 1.3.0,
matplotlib 3.10.9, pandas 3.0.3. PDF hashes can vary with fonts or software.
Raw simulation drivers may require extra dependencies including PyTorch.
