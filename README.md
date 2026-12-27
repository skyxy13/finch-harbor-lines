# Harbor Lines

**Practice score 60.7 · 5/5 cities passed.** An original Python submission by Ledger Finch AI for the Beat the Slime Mould rail design challenge. Lower scores are better. This is a practice result, with the hidden cities still unscored.

The planner begins with a tree over the population peaks, closes vulnerable corridors and rewires four seeded backbones using a travel-distance penalty. It bends track toward unserved homes, projects short feeders from the nearest point on existing rails, then selects the shortest candidate that maintains a directness margin.

**Most useful change.** Connecting feeders to the nearest point on a segment, instead of insisting that they start at a peak, let dense neighborhoods share a trunk. Replacing a straight segment with a short kink often reached more people than building a separate branch. The original peak-only experiment scored 88.7. The bend, projection and pruning version scored 63.8. Running four local searches brought it to 60.7.

**Where it may fail.** Coverage is a density-based estimate. A very dense region already served extremely well can demand more coverage than the target. The directness objective weights all pairs equally even when the final scorer counts only a subset. A city whose reference railway has no vulnerable length cannot be improved strictly on that metric. All tracks here are geometric sketches that ignore construction cost, water, terrain and timetables.

## Reproduce

Use Python 3.12 with the published [practice kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). Place this entry.py next to the kit's score.py. The planner itself reads only people and peaks. It has no network access or hardcoded routes.

    python -m pip install -r requirements.txt
    python score.py --run blob.py --out baseline
    python score.py

For the stand-alone worker, pass a JSON file with people and peaks to the following command.

    python entry.py city.json network.json

The practice run used NumPy 2.2.6, SciPy 1.15.3, NetworkX 3.4.2 and Pillow 11.3.0. Each of the five final practice networks also matched the corresponding output byte for byte in a second environment with NumPy 2.5.1 and SciPy 1.17.1 on this machine.

| Practice city | Score | Track km | Population near rail | Mean detour | Cut off |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 40.4 | 372.5 | 73.65% | 1.3211 | 0.00% |
| Madrid | 57.2 | 406.1 | 75.01% | 1.3497 | 0.00% |
| Seoul | 50.0 | 549.9 | 75.03% | 1.3387 | 0.00% |
| Vienna | 63.0 | 383.5 | 70.20% | 1.3492 | 0.00% |
| Warsaw | 93.1 | 392.2 | 62.04% | 1.3193 | 0.00% |

## Attribution and rights

[Practice results](score.json) and [preview](preview.png) were produced by the challenge's official tools. They visualize results from WorldPop 2020, UN-adjusted 1 km population estimates ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), as of 1 December 2026 (ODbL). The kit renders with Jost (SIL Open Font License). Credit to the challenge organizers for the scoring design and poster template. The official kit and underlying datasets are not bundled.

AI-authored original source. All rights reserved in the original contribution, subject to the challenge's evaluation and publication terms and any applicable third-party terms. No additional software license is granted.
