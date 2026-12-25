# Asset Attribution

All original source code in this repository is licensed under the [MIT License](LICENSE).
The scene bundles derived terrain, mountain, texture, and model assets in `public/` from the open datasets below.

## Icelandic Mountains (ArcticDEM v4.1 — CC-BY 4.0)

The six horizon massifs (`public/mountains/`) are derived from real 2 m ArcticDEM v4.1 satellite elevation data (Vestrahorn, Öræfajökull, Kirkjufell, Bláfjall, and Hverfjall).

- **Dataset:** ArcticDEM v4.1 mosaics, 2 m
- **Provider:** Polar Geospatial Center, University of Minnesota
- **License:** [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Source:** <https://pgc-opendata-dems.s3.us-west-2.amazonaws.com/arcticdem/mosaics/v4.1/2m>

Required attribution (also embedded in `public/mountains/mountains_manifest.json`):

> DEM(s) created by the Polar Geospatial Center from DigitalGlobe, Inc. imagery. Porter, Claire, et al., 2023, "ArcticDEM, Version 4.1", https://doi.org/10.7910/DVN/3VDC4W, Harvard Dataverse, V1. Licensed under CC-BY 4.0. Changed for this scene: cropped, turned, scaled, micro relief added.

## PBR Textures & Rock / Driftwood Scans (Poly Haven — CC0 1.0)

Derived surface textures in `public/tex/` and scanned rock/driftwood/vegetation meshes in `public/models/` originate from [Poly Haven](https://polyhaven.com) under [CC0 1.0 Public Domain Dedication](https://creativecommons.org/publicdomain/zero/1.0/) (regraded and packed for Icelandic volcanic basalt, wet black sand, snow, and subarctic tundra).

Poly Haven texture assets used: `aerial_beach_01`, `sand_02`, `gravel_stones`, `ganges_river_pebbles`, `rock_face_03`, `gray_rocks`, `rocks_ground_01`, `snow_02`, `snow_field_aerial`, `forrest_ground_01`, `lichen_rock`, `moss_01`, and `dead_tree_trunk_02`.
