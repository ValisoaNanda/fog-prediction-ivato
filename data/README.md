# Data

Place these six files in this folder before running the code.

## METAR reports (Iowa Environmental Mesonet)

Download from https://mesonet.agron.iastate.edu/request/download.phtml

- Stations: FMMI (Ivato), VGHS (Dhaka), SKBO (Bogota), one file per station
- Dates: 2005-01-01 to 2025-12-31
- Data: all available variables, including the raw METAR text
- Time zone: UTC; missing values as `M`; comma-separated with header
- Report types: routine reports only
- Save as `FMMI_2005_2025.csv`, `VGHS_2005_2025.csv`, `SKBO_2005_2025.csv`

## ERA5 reanalysis (Open-Meteo)

Download from https://open-meteo.com/en/docs/historical-weather-api as CSV, hourly, UTC, at each airport.

- Variables: temperature_2m, dew_point_2m, cloud_cover, cloud_cover_low, soil_moisture_0_to_7cm,
  soil_temperature_0_to_7cm, wind_speed_10m, wind_speed_100m, boundary_layer_height
- Periods: Ivato 2012-01-01, Dhaka 2016-01-01, Bogota 2010-01-01, each to 2025-12-31
- Keep the file names that Open-Meteo gives (they contain the grid cell):
  `open-meteo-18.75S47.50E1265m.csv` (Ivato), `open-meteo-23.75N90.50E8m.csv` (Dhaka),
  `open-meteo-4.75N74.25W2547m.csv` (Bogota)
