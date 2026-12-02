# Finding training windows in 50-slice volumes

This repeats the [2D proposal experiment](../README.md) with 3D annotations. Every volume is planned and split independently. All selectors finish searching their candidate layouts, even after they find enough windows for validation or reach the geometric count bound.

The [padded-core comparison](padded/RESULTS.md) measures how many cells are fully contained, partially visible, or outside every selected core when using a 3% margin and virtual outer padding. It includes a margin-only control and a separate training-translation probe at both diameters.

The [half-diameter rerun](half-diameter/RESULTS.md) uses objects spanning 32 × 32 × 4 voxels at the original XYZ centers. Pass both `-Volume` and `-HalfDiameter` to the runner. With the same object counts, the fraction of each main field occupied by ellipsoids drops from 11.45% to 1.43%. The 50-slice geometry and the known-answer certificates still apply.

## Geometry

| Quantity | X × Y × Z in training voxels |
|---|---|
| Volume | 4096 × 4096 × 50 or 10000 × 10000 × 50 |
| Patch | 256 × 256 × 32 |
| Margin on each side | 26 × 26 × 4 |
| Buffered footprint | 308 × 308 × 40 |
| Object radii | 32 × 32 × 4 |

Coordinates describe continuous ellipsoids on an integer voxel coordinate system. These are physical spheres if the Z spacing is eight times the XY spacing. Their full extents are 64 × 64 × 8. Only a fully contained object makes a patch eligible. All intersected objects, including partially visible ones, are recorded for split isolation. Counting and timing begin with prepared annotations. A 10000 × 10000 × 50 uint8 raster would take 5 GB (4.66 GiB) for a single channel. The experiment stores centers and spatial indices and never allocates that raster.

A patch can start at any integer Z from 0 to 18. Two buffered windows at the same XY location would need Z origins 40 slices apart to be independent. Hence all independence tests in these particular volumes reduce exactly to XY buffer overlap. The geometric upper bounds are 169 and 1024 windows respectively. Candidate generation, containment, coverage, scoring and split isolation still use all three coordinates.

## Inputs and selection

- For each of 20 placement seeds and each volume width, generate a volume with ten 512 × 512 × 32 fields of 56 objects each and another with thirty 256 × 256 × 16 fields of seven objects each. The two field sizes differ eightfold in volume and have identical object density. Add three or four auxiliary 232 × 232 × 16 fields with ten objects each, plus 100 scattered objects outside all the fields. Sample centers uniformly within the legal extent and reject overlapping spheres. Keep annotated fields disjoint in 3D.
- For each seed generate a 4096 × 4096 × 50 control containing 2,000 scattered, non-overlapping objects. Also generate separate known-answer volumes for each width and each group count from 14 through 21. Reuse the proven XY witness arrangement from the 2D experiment, vary object depths, and include objects touching both Z faces. The close pair shares a depth so the middle patch can see both. Verify the 3D witnesses before planning. The group-count upper bound holds because Z cannot separate a pair of buffered windows here.
- Compare F (fixed grid), A (shifted grids), E (shifted grids plus borders), B (A plus binned instance centers), C (B plus group recentering), D (A plus every instance center and group), K (E plus binned centers), and H (K plus object-at-corner placements). Compare greedy and greedy with one-for-two exchanges for each candidate pool except F, which is already one disjoint layout.
- Grid strides are 308 × 308 × 40. Try all eight combinations of the half-stride shifts. In Z the nominal 20-slice shift clamps to the last legal origin, 18. The two depth phases are therefore 0 and 18. E, K and H include the far XY borders at both depth phases. Binned seeds use 154 × 154 × 20 bins, choosing the object closest to the bin center in units of bin size. H also tries placing its bounds at all eight corners of a core. Group proposals use the 3D bounding box of objects whose centers are inside the seed core.
- Try every prescribed starting grid and an empty start for the greedy selectors. Finish all applicable one-for-two exchanges. Choose the most independent eligible windows found. On equal counts prefer a feasible holdout, then more complete objects. Assign fixed validation locations using the same single-source budget and shared-instance checks as in 2D. No other volume participates in that decision.
- Measure proposal generation and selection/splitting separately. An independent full scan checks selected windows, object intersections and split isolation. Report exact misses on certified fixtures, paired deficits on clustered fixtures, sparse-object windows on each side of the split and warmed planning times. These runs measure window planning on one CPU.

## Reproduce the measurements

From this directory run the following PowerShell command with JDK 17+ and a Python 3 interpreter. The Python report needs only the standard library.

```powershell
..\run.ps1 -Volume -JavaHomePath $env:JAVA_HOME -PythonPath "$env:USERPROFILE/.local/share/appose/jdll-win-x86-no-cuda/.pixi/envs/default/python.exe"
```

The [results report](RESULTS.md) includes all variant comparisons and independent per-volume validation splits. The [raw observations](results/runs.csv) include candidate counts, selected windows, complete-object coverage and allocation for every seed. The proof that XY overlap alone determines buffer conflicts depends on the specified stack depth. A deeper volume can accommodate windows separated along Z and requires 3D packing.
