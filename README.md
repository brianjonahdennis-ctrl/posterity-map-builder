# Posterity map builder

Builds the 3D driving map of Nigeria used by the Posterity game: buildings, roads, bridges, railways,
water and place names, in blocks of about 39 km, uploaded to Cloudflare R2 for the game to stream.

- `nigeria.py`: plans the blocks (cities first), builds them in parallel, uploads each one, marks it done.
- `drive3d/`: turns map data into 3D tiles (glTF) and road files.
- `.github/workflows/build-nigeria.yml`: runs the build on GitHub's runners, 20 machines at a time,
  every 6 hours until every block is done. Start it by hand from the Actions tab ("Run workflow");
  put a block such as `521,493` in "only" for a single test block.

Needs repository secrets `R2_ENDPOINT`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` (an R2 API token
limited to the `posterity-world` bucket, Object Read & Write).

## Data and credits

- Map data © OpenStreetMap contributors (ODbL), via the Overture Maps Foundation
  (https://overturemaps.org; release pinned in `drive3d/fetch.py`). Building outlines in Overture also come
  from Google Open Buildings (CC BY 4.0 / ODbL) and Microsoft Building Footprints (ODbL).
- Extra roads that OpenStreetMap lacks: Microsoft Road Detections (ODbL)
  (https://github.com/microsoft/RoadDetections; `drive3d/extra_roads.py`, credited in each build's index).
- Settlement names, named facilities (health, schools, churches, mosques, markets, police, fire, post,
  government, factories, substations) and filling station locations: GRID3 Nigeria; CIESIN, Columbia
  University (CC BY 4.0, https://grid3.org; point layers only, `drive3d/grid3.py`, credited in each build's index).
  Filling stations are shown with invented brands, never a real company's name or colours.
- Building heights and settlement types: GHSL (Global Human Settlement Layer), European Commission, Joint
  Research Centre (CC BY 4.0, https://ghsl.jrc.ec.europa.eu): GHS-BUILT-H R2023A average net building height
  and GHS-SMOD R2023A 2020 settlement model (`drive3d/ghsl.py`). Used only where the building has no mapped
  height or floor count.
- Trees and bushes: Kenney Nature Kit, CC0 (`assets/kenney-nature-kit/License.txt`).
