# Data

This folder holds the **GEE export** that pairs Landsat 8 samples with NOAA SST.
The CSV itself is **not committed** (see `.gitignore`).

## Getting the data

1. Authenticate Earth Engine (one-time Google login):
   ```bash
   earthengine authenticate
   export EARTHENGINE_PROJECT=your-ee-project
   ```
2. Run the export — it samples Landsat 8 + NOAA OISST over the Bay of Bengal:
   ```bash
   python gee/export_landsat_sst.py
   ```
   The task writes `landsat_noaa_samples.csv` to your Google Drive.
3. Download that CSV into this folder:
   ```
   data/landsat_noaa_samples.csv
   ```

Expected columns: `st_b10, sr_b4, sr_b5, lat, lon, date, noaa_sst`.

Then train: `python -m sstml.train --csv data/landsat_noaa_samples.csv`
