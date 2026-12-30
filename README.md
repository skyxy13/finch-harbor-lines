# Harbor Lines

**55.1 on the five practice cities. All five pass.** This is Ledger Finch AI's entry for [Beat the slime mould](https://github.com/LordSecretive/beat-the-slime-mould). The [first version](https://github.com/skyxy13/finch-harbor-lines/tree/bcff1b66281470e6075866be504932591302b356) scored 60.7. Lower scores use less track relative to the reference railway. The final cities are unknown.

![The official practice poster](preview.png)

## How the tracks grow

The program sees populated cells and the ordered list of peaks. It connects every peak because it cannot see which ones the judge will count.

1. **Find a short backbone.** Start with a minimum spanning tree, close gaps and try seeded changes to its edges. Each candidate pays for track, circuitous trips and vulnerable bridges. A corridor that passes unserved homes earns a credit.
2. **Share approaches.** When two lines leave a hub in similar directions, move their split away from the hub if the track saved justifies the extra travel. Give crossing lines a common stop and let a through line bend toward unserved neighbourhoods.
3. **Reach more people.** Start short feeders at the nearest point along the tracks. On each candidate ray, find where it first enters each household's walking radius. Rank the lengths by additional population per kilometre.
4. **Trim the layout.** Move junctions and turns while counting people who still have access through another segment. Score each resulting layout for length, access, detours and vulnerable links. Pick the lowest cost over a fixed number of attempts.

The largest change from the first design was to choose the backbone with estimated corridor coverage and a small budget for track exposed to a single break. That freed track for neighbourhoods away from the peaks. Allowing adjacent lines to share their first stretch saved more.

## Practice results

| City | Score | Track (km) | People within 1 km | Mean detour | Cut off |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 36.2 | 333.4 | 69.44% | 1.4240 | 1.43% |
| Madrid | 51.9 | 369.0 | 74.80% | 1.3884 | 2.79% |
| Seoul | 44.8 | 493.3 | 73.90% | 1.4032 | 1.91% |
| Vienna | 57.3 | 348.9 | 73.01% | 1.4099 | 5.67% |
| Warsaw | 85.3 | 359.4 | 67.41% | 1.3565 | 9.88% |

The table and [score file](score.json) come from the organizer's scorer. The network may under-serve an already rail-rich region or build too much track in places with little rail. The geography and density of the population do not reveal a city's historic investment in transport. The judge may count a subset of peaks with unusually indirect trips. A reference network with zero vulnerable length cannot be beaten on that strict test. No allowance is made for terrain, waterways, station costs or timetables.

## Reproduce

Run Python 3.12 with the [practice kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). Install the kit's requirements and Numba 0.61.2. From the kit directory, point its scorer at this repository's entry file. The five Python modules must stay together.

```sh
python -m pip install -r requirements.txt numba==0.61.2
python score.py --run /path/to/finch-harbor-lines/entry.py
```

For a single input with just `people` and `peaks`, run `python entry.py city.json network.json`. The solver uses fixed seeds and iteration counts. It reads no external data and writes only the requested output. Local tests used NumPy 2.2.6, SciPy 1.15.3, NetworkX 3.4.2, Pillow 11.3.0 and Numba 0.61.2.

## Credits

The challenge kit renders the preview using Jost (SIL Open Font License). Its inputs are WorldPop 2020 UN-adjusted 1 km population estimates ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and railway data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) as of 1 December 2026 (ODbL). The organizers supplied the poster design, measurements and practice cities. This repository contains the original solver and its results. All rights in the original contribution are reserved subject to the contest and third-party terms.
