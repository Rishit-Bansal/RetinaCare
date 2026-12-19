# Licence for the trained models and sample photos

The source code in this repository is under the GNU Affero General Public License v3.0 (see `LICENSE`). The download
on the GitHub Releases page (`RetinaCare-models-and-photos-v1.0.0.zip`) is not code and has its own terms.

## Trained models

The files in `models/release/` and `models/model_card.json` are released under the
**Creative Commons Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0)**:
https://creativecommons.org/licenses/by-nc/4.0/

- You may use, share and adapt them for **non-commercial** research and teaching, with credit to this project.
- The severity model was trained only on the four infant training datasets (FARFUM-RoP, Czech RIDIRP, HVDROPDB and
  SZEH), which carry CC BY 4.0 or CC0 licences. The vessel network was first trained on five adult vessel datasets
  (DRIVE, STARE, CHASE_DB1, HRF and FIVES), each used under its own terms. APTOS 2019 photos are not part of any
  released model.
- The models have no clinical validation. **Screening support only. Not a diagnosis.**

## Sample and demo photos

The photos in `sample_photos/` and `data/raw/` come from public datasets and keep their **original licences**. They are
not relicensed by this project. Credit the dataset creators when you use them:

| Dataset | Source | Licence |
|---|---|---|
| FARFUM-RoP (Iran) | figshare, doi 10.6084/m9.figshare.c.6721269.v2 | CC BY 4.0 |
| Czech RIDIRP (Ostrava) | figshare, doi 10.6084/m9.figshare.c.6626162.v1, and a Kaggle mirror | CC BY 4.0 (figshare), CC0 (Kaggle) |
| HVDROPDB (Pune, India) | Mendeley Data xw5xc7xrmp, version 3 | CC BY 4.0 |
| SZEH (Shenzhen, China) | figshare, doi 10.6084/m9.figshare.25514449 | CC BY 4.0 |
| Macretina (Indore, India) | figshare item linked from Trivedi et al. 2025, Sci Rep | CC BY 4.0 |

Do not use the photos commercially. The full notes for each dataset are in `reports/DATASETS_FOUND.md`.
