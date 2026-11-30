# Gravity / Magnetics input format

Load a comma-, semicolon-, tab- or whitespace-delimited `.csv`, `.txt` or `.dat`
station file; a semicolon or tab file may write its decimals with commas.
The first three columns are read in this order:

| Column | Meaning / unit |
|---|---|
| `x` | Easting / map X, metres |
| `y` | Northing / map Y, metres |
| `value` | Gravity anomaly in **mGal**, or total-field magnetic anomaly in **nT** |

```csv
x,y,value
100,200,0.213
125,210,0.147
```

- Choose the matching **Field type**. Use projected metre coordinates.
- A header is optional and non-numeric leading rows are ignored. A fourth
  column, when there is one, is read as each station's elevation in metres
  (the panel then says "per-station z_m"): remove any other column, such as a
  line number, from the file. Columns after the fourth are ignored.
- Set body parameters and magnetic field inclination, declination and strength
  in the panel.
- After loading, inspect the field and optionally remove a regional trend
  before gridding or inversion.
