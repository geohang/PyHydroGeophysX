# Hydro → Geophysics input format

## A ParFlow run

Open the folder ParFlow wrote its outputs to: `<run>.out.satur.*.pfb`,
`<run>.out.porosity.pfb` and, when the run printed it, `<run>.out.mask.pfb`.
The page converts it once into the project's scratch folder and reads it from
there; it converts again when the run's files change.

- ParFlow counts layers from the bottom and rows from the south. The page
  shows layer 0 as the top layer and the northern row at the top of the map.
- Cell sizes and layer thickness come from the files' header (`dx`, `dy`,
  `dz`). A run with variable dz needs its `<run>.out.dz_mult.pfb` in the
  folder too, or every layer is taken as `dz` thick.
- The ground surface is the top of the grid. A terrain-following model's land
  surface is not in its outputs, so the section's surface is flat.
- Water content is saturation times porosity; cells outside the mask are left
  out.
- **Time step** counts the saved outputs from 0; the panel lists the ParFlow
  output numbers they are.

## Arrays

Or select a folder containing these four NumPy arrays (`np.save`):

| File | Shape | Meaning |
|---|---|---|
| `Watercontent.npy` | `(n_time, n_layers, ny, nx)` or `(n_layers, ny, nx)` | Volumetric water content, fraction |
| `Porosity.npy` | `(n_layers, ny, nx)` | Porosity, fraction |
| `top.npy` | `(ny, nx)` | Ground elevation, metres |
| `bot.npy` | `(n_layers, ny, nx)` | Layer-bottom elevations, metres |

- Use matching grid dimensions and layer counts across files.
- Layers run from the surface downward; elevations increase upward.
  Interfaces are `top`, `bot[0]`, `bot[1]`, and so on.
- Water content and porosity are fractions, not percentages.
- A cell is 1 m across unless the folder has a `grid.json` with the cell
  width along a row and along a column in metres, `{"dx": 5.0, "dy": 5.0}`;
  profile distances are in metres with it.
- For time-dependent water content, choose the **Time step** in the
  Hydrologic model panel.

- Mark cells outside the model domain with NaN in `bot.npy` (and in
  `Watercontent.npy`), as MODFLOW's inactive cells are. The maps leave them
  blank, and their `top` is ignored (MODFLOW writes 0 there): a profile that
  crosses them takes its ground surface from the active cells beside them.

Example: `Watercontent.npy` `(10, 14, 194, 157)`, `Porosity.npy` and `bot.npy`
`(14, 194, 157)`, and `top.npy` `(194, 157)`.
**Use example / context data** loads this MODFLOW catchment model, the one
`examples/Ex_ERT_workflow` uses, on its snapshot 5 and its profile
(115, 70) → (95, 180).
