# Informal plausibility check (Table S14)

Five raters (the first author and four colleagues with design backgrounds) compared 40 original–generated pairs
(ten per joint ΔPPS–SFI state) in a self-contained browser page, answering the calibration-survey question.
This is an informal check, not a perception study.

- `responses/` — anonymized response files (random rater code, age range, background, whether the rater had lived or worked in Haining, choices, response times). No names or contact details were collected.
- `pair_key.csv` — pair identifiers, image IDs, joint state, ΔPPS, SFI and class IoUs (no images).
- `analyze_informal.py` — exclusion rules and two-way bootstrap (raters × pairs):
  `NBOOT=5000 python analyze_informal.py responses pair_key.csv results`
- `link_informal_to_indicators.py` — links pair-level preference to indicator changes.
- `results/` — outputs reported in Table S14.
- `instrument/informal_check_instrument_no_images.html` — the browser page used by the raters (Chinese interface; 40 pairs, 4 side-swapped repeats, 2 attention checks, randomized order and side), with the embedded images removed.

Stimulus images are not included (raw Baidu images are not redistributed).
