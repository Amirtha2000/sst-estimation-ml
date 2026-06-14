# Data

The training table — Landsat 8 thermal samples matched to CERSAT in-situ SST —
goes here. It is **not committed** (see `.gitignore`).

Expected CSV (raw Landsat 8 digital numbers; `sstml/data.py` converts them to
brightness temperature in °C):

```
b10_dn, b11_dn, lat, lon, date, insitu_sst
```

## Getting the data

1. Upload your CERSAT in-situ table (lat, lon, date, insitu_sst) as an Earth
   Engine asset and set `INSITU_ASSET` in `gee/export_landsat_sst.py`.
2. Authenticate and export:
   ```bash
   earthengine authenticate
   python gee/export_landsat_sst.py     # writes landsat_insitu.csv to Drive
   ```
   (GEE caps table size — split the in-situ asset into ≤1000-point chunks and
   concatenate the CSVs, as in the original study.)
3. Download to `data/landsat_insitu.csv`, then:
   ```bash
   python -m sstml.train --csv data/landsat_insitu.csv
   ```

Protocol: train on 2013–2014, test on 2015.
