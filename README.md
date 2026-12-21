# Web scenes → my phone photos: how much does a scene classifier lose, and does it know when it is unsure?

DSSC5113 Deep Learning, final project (Option A)
Author: Nurlankyzy Dilnaz (GitHub: dilya17)

## Research question
How much macro-F1 does an image scene classifier trained on public web images lose when it is tested on my own phone photos, and can calibrated confidence with selective prediction (abstention) recover reliable accuracy on that shifted data?

## Hypothesis
1. Both models lose accuracy on phone photos compared with the in-distribution validation set, because the phone photos have night scenes, haze, snow, occlusions and local landscapes that are rare in the web data.
2. A fine-tuned ImageNet-pretrained ResNet-18 loses less than a small CNN trained from scratch.
3. Temperature scaling fitted on validation data lowers calibration error, but the abstention threshold chosen on validation will not give the same coverage/accuracy on phone photos (the threshold does not transfer under shift).

## Data

### Test set (`test_set/`): my own phone photos only
- **206 photos, 6 classes**: street 41, buildings 40, mountain 36, water 33, forest 29, glacier 27.
- Taken by me with my phone between 2021 and 2026 (Almaty and the Almaty region, other parts of Kazakhstan, Kyrgyzstan, South Korea).
- Labeled by hand **before any training**, and committed to this repository before any model was trained (see commit history).
- `test_set/photos.csv` lists every photo: class, original file name, date taken, camera, `place_id`, `blurred`.
- Originals with full metadata are kept offline by the author and can be shown on request.
- **Never used for training, validation, model selection, temperature fitting or threshold choice.**

### Training data
- Intel Image Classification (cleaned version, Hugging Face `dnth/clean-intel-scene-classification`; duplicates and broken files removed). Original Kaggle dataset: https://www.kaggle.com/datasets/puneet6060/intel-image-classification
- License of the original images: "© Original Authors" (not specified). Used **for training only**; approval requested from the instructor on 16.12.2026. Approval status: _<fill in>_.
- Classes: buildings, forest, glacier, mountain, sea, street. My class **water** = Intel **sea** (lakes and rivers are mapped to "sea"; this is an additional domain shift).
- Split: stratified 85 % train / 15 % validation, fixed seed. The validation set is the in-distribution reference.

## Labeling rules
Applied to every photo, decided before training.

1. **Largest area first.** A photo gets the class that covers the largest part of the **ground scene**. The sky is ignored.
2. **Street vs. buildings.** Street when road, sidewalk, crosswalk or paved square is the main area and the view is at street level. Buildings when one building or a group of buildings fills most of the frame. Close elevated views of buildings count as buildings.
3. **Tree-lined roads and paved paths → street.** Narrow dirt trail inside woods → forest.
4. **Forest** = trees (with or without leaves) fill most of the frame, and **no road or city is clearly visible** (small glimpses through trees are allowed). City parks dominated by lawns, paths, benches or lamps are excluded.
5. **Glacier vs. mountain.** Glacier when snow or ice covers more than half of the ground scene (following Intel, where "glacier" mostly means snow-dominated mountain scenes). Otherwise mountain.
6. **Water** = natural lake, river or sea that is the largest ground area, with shoreline or horizon. Close-ups of a water surface and man-made pools or fountains are excluded.

### Excluded
- Elevated city panoramas, including "city with mountains behind".
- Photos where more than half of the frame is sky **and** the ground scene is unclear or too dark.
- Frozen rivers (ambiguous between water, glacier and buildings).
- Flowers, bushes and plant close-ups; meadows and fields; aerial views (no matching class).
- Photos too blurry or too dark to label confidently.
- Exact duplicates and multiple versions of the same photo.

### Ambiguous examples
| Example | Decision | Reason |
|---|---|---|
| Paved square in front of a government building | street | pavement is the largest area |
| Painted building with paved street in front | buildings | building is the main subject, street almost as large |
| Snowy Shymbulak ski slope with lifts | glacier | snow > 50 % of the ground scene |
| Snowy Medeu slopes with dark spruce | mountain | snow < 50 % of the ground scene |
| Frozen river with buildings | excluded | water vs. glacier vs. buildings |
| Night city panorama from Kok-Tobe | excluded | elevated panorama |
| Spruce forest along a road with a guardrail | excluded | road in view |

## Known properties of the test set (and how they are handled)
- **Several photos per place.** Some places (e.g. Shymbulak, Medeu, Bogdanovich glacier, Issyk-Kul) contribute several photos (up to ~16) from different angles. Photos from one place are not independent, so all confidence intervals use a **place-level bootstrap** (resampling places, not single photos), using `place_id`.
- **Selection bias.** Many photos were originally taken because the scene looked nice (good light). The test set still includes hard conditions (night, fog, smog, snow, backlight, occlusion); failures are grouped by cause in the failure gallery.
- **Class imbalance.** 27-41 photos per class; macro-F1 weights all classes equally, so small classes (glacier, forest) have wider intervals.

## Privacy
- GPS and all other metadata are removed from the repository copies (`prep_test_set.py` re-saves images without EXIF and checks for GPS).
- Recognizable faces and readable license plates are blurred (`blurred=yes`).
- No home addresses or documents appear in the photos.

## Method
- **Models:** (a) small CNN trained from scratch; (b) ResNet-18 pretrained on ImageNet, fine-tuned. Same epochs, optimizer schedule, input size (224) and augmentation; **3 seeds each**. Every run, including failed ones, is logged in `results/runs.csv`.
- **Preprocessing (identical for all evaluation images):** resize short side to 256, center crop 224, ImageNet normalization.
- **Metrics:** macro-F1 (main), accuracy, per-class F1, confusion matrix.
- **Uncertainty:** 95 % bootstrap CIs. Validation: resample images. Test: resample places. Paired bootstrap for ResNet vs. CNN; bootstrap of the drop (val − test).
- **Calibration:** temperature scaling fitted on validation only; ECE (15 bins) and reliability diagrams before and after, on validation and test.
- **Selective prediction:** abstain when max softmax probability < threshold τ. τ chosen on validation (target: 95 % accuracy on answered images); coverage-accuracy curves on validation and test.
- **Failure gallery:** ≥ 12 test errors grouped by cause.

## How to reproduce
1. `python3 prep_test_set.py --src <exported folders> --dst test_set`
2. Open `scene_shift.ipynb` in Google Colab (GPU), add a Hugging Face token as the Colab secret `HF_TOKEN`, upload or clone this repo, and run all cells.
3. Results are written to `results/`.

## Results
_<filled in after training>_

| Model | Val macro-F1 | Phone macro-F1 | Drop | ECE before → after (phone) |
|---|---|---|---|---|
| Small CNN (3 seeds) | | | | |
| ResNet-18 FT (3 seeds) | | | | |

## Limitations
_<filled in after analysis>_
