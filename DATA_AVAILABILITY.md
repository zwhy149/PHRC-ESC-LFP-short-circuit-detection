# Data Availability

This repository does not redistribute the raw battery test files.

The released material includes:

- source code for feature extraction, transfer training, evaluation, and plotting;
- processed prediction and summary tables generated from the local experiments;
- exported manuscript figures in PNG, TIFF, PDF, and SVG formats.

To rerun the full pipeline, configure local raw-data paths with environment variables:

- 5 Ah source-domain LFP voltage files;
- 100 Ah target-domain LFP voltage files;
- public positive-only external short-circuit files.

An example configuration is provided in `config/paths.example.env`.

The public dataset is treated as positive-only in the provided analysis, so it supports positive-recall and delay checks but not specificity estimation.
