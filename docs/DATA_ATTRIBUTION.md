# Data attribution

## Google — Isolated Sign Language Recognition (Kaggle competition `asl-signs`)

slapp's sign recognition model (`app/public/model/`) was trained on this dataset, and the sign demo
animations (`app/public/demos/<sign>.json`) are landmark recordings taken from it (lightly reduced: hand and
upper-body pose landmarks only, coordinates rounded to 3 decimals).

- **Dataset:** Google — Isolated Sign Language Recognition (`asl-signs`), MediaPipe Holistic landmarks of
  250 isolated American Sign Language signs, recorded by Deaf signers (derived from the PopSign ASL project,
  Georgia Institute of Technology / National Technical Institute for Deaf, Rochester Institute of Technology).
- **Source:** https://www.kaggle.com/competitions/asl-signs/data
- **Citation:** Ashley Chow, Glenn Cameron, Manfred Georg, Mark Sherwood, Phil Culliton, Sam Sepah,
  Sohier Dane, Thad Starner. *Google - Isolated Sign Language Recognition.* Kaggle, 2023.
  https://kaggle.com/competitions/asl-signs
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- **Changes made:** landmark subsets were extracted and converted to float16 for training; a classifier was
  trained on them (the model weights are a derived work); for demos, one recording per sign was selected and
  re-encoded as JSON (hands + pose landmarks 0–24, 3-decimal rounding, frames without any hand trimmed from
  the start and end). Each demo file names its source participant id in its `source` field.
- No endorsement by Google, Kaggle, Georgia Tech, RIT/NTID or the signers is implied.
