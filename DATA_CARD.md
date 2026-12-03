# MetroPT-3 data card

Official source and operator event table are on the [UCI record](https://archive.ics.uci.edu/dataset/791/metropt%2B3%2Bdataset). Davari, Veloso, Ribeiro and Gama are credited under CC BY 4.0. See DOI [10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R).

The archive was verified on December 3, 2026. It contains the 218,300,507-byte CSV and the original data-description PDF. The archive SHA-256 is `aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a`. The CSV SHA-256 is `db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24`.

The file contains 1,516,948 rows and 17 columns, including the unnamed index and timestamp. Analog signals are TP2, TP3, H1, DV_pressure and Reservoirs in bar, Oil_temperature in °C, and Motor_current in A. Digital signals are COMP, DV_eletric, Towers, MPG, LPS, Pressure_switch, Oil_level and Caudal_impulses. Digital values are binary. Source spelling is retained.

Timestamp coverage is 2020-02-01 00:00:00 through 2020-09-01 03:59:50. The modal interval is 10 seconds, observed 1,337,521 times. There are 331 gaps above 60 seconds. The longest gap is 172,918 seconds. UCI reports both 1 Hz and 0.1 Hz. The actual file is irregular with a 0.1 Hz nominal cadence.

The audit found zero missing cells, infinite sensor values, exact duplicates, duplicate timestamps, conflicting timestamps and out-of-order observations. Thus no sensor rows were discarded on those grounds. The audit JSON stores all ranges, digital distributions and timestamp statistics.

| Event | Start | End | During-event samples |
| --- | --- | --- | ---: |
| E01 | 2020-04-18 00:00 | 2020-04-18 23:59 | 8,657 |
| E02 | 2020-05-29 23:30 | 2020-05-30 06:00 | 2,360 |
| E03 | 2020-06-05 10:00 | 2020-06-07 14:30 | 17,315 |
| E04 | 2020-07-15 14:30 | 2020-07-15 19:00 | 1,622 |

UCI repeats report number 1 and gives an inconsistent April 30 maintenance note for the May failure. The internal IDs preserve the original intervals and the note is not used for labels. The exclusion period adds an assumed 24-hour recovery interval. A negative window has no documented onset and a sufficiently observable future horizon. Unreported events can remain in the negative class.

The supervised split is project-specific. Training ends before June 1, validation before July 1 and test continues through available data. UCI's first-month suggestion would omit documented positive training examples for this formulation. The manifest records every candidate and exclusion. The exclusion counts are 9,405 training, 2,253 validation and 5,249 test. Gap-based eligibility reduces the monitored duration and can bias which operating conditions are represented.

## Phase II scientific audit

The [scientific audit](SCIENTIFIC_AUDIT.md) splits the frozen exclusions into missing history samples, endpoint and internal gaps, partition boundaries, active failure and assumed recovery. It also reports independently overlapping conditions.
