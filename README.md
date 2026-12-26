# Did the ground change, or did the satellite just fly past a little further away?

![Radar image of Teide, a quiet pair and the storm](docs/images/maps.png)

*Teide, Tenerife, February 2026. Orange: the radar echo changed. © ICEYE, CC BY 4.0.*

From 11 to 26 February 2026 the same ICEYE satellite imaged the volcano Teide every night at 02:13 UTC. Radar
images like these keep the phase of the echo. If the fine pattern of the phase stays the same, then the leaves
and stones on the ground have not moved, not even by a centimetre. The measure for this is **coherence**: 1
means nothing changed, 0 means everything did.

The hope is that low coherence shows where something happened. This project tests that on 120 image pairs.

## Answer

**Mostly it shows how far apart the two orbits were.** On quiet days, orbit distance alone explains 86 to 95%
of the ups and downs of coherence. The number of days between the images explains only 19 to 24%.

![What lowers coherence, and which day stands out](docs/images/charts.png)

| Ground | Best possible | Lost per 100 m between the orbits | Lost per day |
| --- | ---: | ---: | ---: |
| Bare ground | 0.88 | 10% | 1.1% |
| Grass and low plants | 0.86 | 10% | 1.3% |
| Shrubs | 0.64 | 12% | 2.2% |
| Trees | 0.59 | 13% | 2.4% |

- **A simple rule cries wolf.** "Coherence below 0.4 means change" reports up to 32% changed ground on quiet
  days. The further apart the orbits, the more it reports.
- **Comparing with the expected value works.** The model says what each place should show for this orbit
  distance and this many days. Then quiet days report 0.2 to 4.9%, and one day stands out: 26 February with
  32%, compared with the 24th.
- **A storm was coming in.** On the 25th, between the two images, Spain's weather service measured 31 mm of rain
  at Aguamansa (1,065 m) on the north slope. The full storm came on the 26th, after the image: 80 to 91 mm of
  rain and gusts of 127 km/h at the Izaña observatory, both the highest of the month among its main stations.
  The roads to Teide were closed for snow.
- **The change stops at about 2,400 m.** 85% of the ground changed at 1,000 to 1,200 m, 26% at 2,000 to
  2,200 m and 1 to 7% above 2,400 m. This is not just because forest grows lower down: grass alone goes from
  75% to 5%. It fits the reports: rain had reached the forest belt, but the hardest rain at Izaña (2,370 m)
  came at 20:25 UTC, 18 hours after the satellite had passed.

All numbers: [`results/summary.json`](results/summary.json), every pair in
[`pairs.csv`](results/pairs.csv), every day in [`days.csv`](results/days.csv), the storm by height and land
cover in [`last_day_by_height.csv`](results/last_day_by_height.csv).

## Why orbit distance matters

Seen from a slightly different angle, the many small echoes inside one pixel add up differently. Tree crowns
and rough lava suffer most, because their echoes come from different heights. The orbits here were up to 950 m
apart. For flat bare ground the signal would be lost completely only at about 4.6 km.

## How it works

1. **Read:** only the part around the summit is read from each 3.6 GB file, over the network
   ([`slc.py`](src/dailycoh/slc.py)).
2. **Line up:** high ground shifts more than low ground when the orbit changes, here by up to 13 pixels. The
   shift is calculated from the orbit and an elevation model, and one constant per image is measured. What is
   left differs by 0.01 to 0.13 pixels from block to block ([`geometry.py`](src/dailycoh/geometry.py),
   [`stack.py`](src/dailycoh/stack.py)).
3. **Coherence:** slopes make the phase turn steadily, which would look like change. Each small block is
   turned back by its own frequency first ([`coherence.py`](src/dailycoh/coherence.py)). Two images that do not
   match at all give 0.12, the floor of the method.
4. **Expected value:** for every 10 m cell, a model learns from the pairs of quiet days how coherence falls
   with orbit distance and time. The day under test is never part of it
   ([`analyse.py`](src/dailycoh/analyse.py)).
5. **Change:** a new image is compared with the closest orbit of the last three days. A cell has changed when
   it keeps less than 60% of the expected coherence.

A check on the geometry: sliding the elevation model up and down until it matches the radar image gives a
height offset of 46.5 m. The official geoid model says 48.2 m. The difference is about what the slower radar
wave in air explains.

## Run it

Python 3.10 or newer and 8 GB of memory, no account needed. The download is about 4 GB. Here it took 6
minutes, and `dailycoh run` 16 minutes on two processor cores.

```
pip install -e ".[dev]"
dailycoh download
dailycoh run
pytest
```

`outputs/` then holds one map per day for QGIS. The figures: `pip install -e ".[figures]"`, then
`python scripts/figures.py`.

## Known limits

- One mountain, one satellite, 16 days, and only one real event to test on.
- Coherence says that the echo changed, not why. Rain, wind in the trees and snow look the same here.
- Which days were quiet comes from weather reports, not from a sensor on the ground. The image of 25 February
  counts as quiet, because it was taken at 02:13, before most of the rain of that day.
- Slopes that face the radar too steeply are left out, about 4% of the area.
- Radar and weather times differ: the image is a moment at 02:13 UTC, the rain figures are sums over 24 hours.

## Data and credits

- Radar images: ICEYE Open Data, CC BY 4.0, stack `tenerife`
  ([catalogue](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/catalog.json)).
- Heights: Copernicus DEM GLO-30, © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided
  under Copernicus by the European Union and ESA. Land cover: © ESA WorldCover project 2021, CC BY 4.0.
- Rain: AEMET, monthly summaries for [Spain](https://www.aemet.es/documentos/es/serviciosclimaticos/vigilancia_clima/resumenes_climat/mensuales/2026/res_mens_clim_2026_02.pdf)
  and the [Canary Islands](https://www.aemet.es/documentos/es/serviciosclimaticos/vigilancia_clima/resumenes_climat/ccaa/canarias/avance_climat_coo_feb_2026.pdf).
  Snow and roads: [RTVC, 26 February 2026](https://rtvc.es/cortados-los-accesos-al-teide-por-la-orotava-y-la-esperanza-26-febrero-2026/).

The code was written with the help of an AI coding assistant. MIT licence.
