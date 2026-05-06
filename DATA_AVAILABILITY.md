# Data Availability

This repository provides the processed features, predictions, metrics, audit tables, and publication figures required to inspect the reported model behavior.

The raw 5Ah and 100Ah battery test files are not included in this public package by default. They may be released separately, shared on reasonable request, or deposited in an institutional repository if laboratory data-release rules allow it.

Recommended manuscript wording:

> The code, processed feature tables, trained model artifacts, prediction tables, and plotting scripts supporting the reported results are available in the accompanying GitHub repository. The 100Ah experimental records are real laboratory measurements confirmed by the authors. Raw battery test files are available from the corresponding author upon reasonable request, subject to laboratory data-use restrictions.

The sanitized paths used in this repository are placeholders:

- `data/5Ah/...`: 5Ah source-domain records;
- `data/100Ah/...`: 100Ah target-domain records.

If raw data are provided, place them under these paths or set the environment variables:

```powershell
$env:PHRC_ESC_5AH_ROOT = "path/to/5Ah/raw/data"
$env:PHRC_ESC_100AH_ROOT = "path/to/100Ah/raw/data"
```
