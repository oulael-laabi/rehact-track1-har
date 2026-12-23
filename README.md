# Recognising physiotherapy exercises from two wearable accelerometers

My solution to **Track 1 (Wearable Sensors and Rehabilitation)** of the Deep.Lab ReHAct 2026 hackathon, organised by Université Paris 8 and its partners.

**Tied for 2nd place out of 15 participants, with 98.44% macro F1 on the private leaderboard.**

## The task

Identify which of 7 physiotherapy exercises a person is doing, from one accelerometer on the wrist and one on the thigh. The model gives one prediction per 5-second window, for people it has never seen. Only classical machine learning was allowed: no neural networks, no pretrained models, no external data.

The training set has 22 subjects and 176 recordings. The test set has 63 recordings (1,375 windows).

## Results

| Evaluation | Result |
|---|---|
| Private leaderboard | 98.44% macro F1 |
| Public leaderboard | 98.37% macro F1 |
| 5-fold validation, split by subject | 97.7% macro F1, 3 of 176 recordings misclassified |
| Leave-one-subject-out validation | 3 of 176 recordings misclassified |

The hyperparameters were tuned on the same 5 subject folds, so that score may be slightly optimistic. Leave-one-subject-out and 5 random seeds served as extra checks.

![Confusion matrix](figures/confusion_matrix.png)

## Approach

1. **Preprocessing.** Signals are resampled to a regular 100 Hz grid, because the real rates were 96.4 Hz (wrist) and 102.9 Hz (thigh). Gravity is kept, since it carries posture.
2. **Features.** Each window gives 187 features: posture, amplitude and shape, frequency content, and wrist-thigh coordination.
3. **Window model.** The probabilities of Logistic Regression, Random Forest and Extra Trees are averaged. Scaling, number of features and hyperparameters are tuned together with HyperOpt (200 trials).
4. **Recording model.** The same three models are trained on whole-recording summaries. Their output is averaged with the window predictions, smoothed over the recording. The rules allowed using this context.

### Where the score comes from

Window macro F1, validated by subject:

| Step | Macro F1 |
|---|---|
| Official baseline (24 features, Logistic Regression) | 0.678 |
| 187 features | 0.888 |
| Selection of 40 features | 0.923 |
| Smoothing over the recording | 0.949 |
| Ensemble of three models | 0.956 |
| Recording-level model | 0.964 |
| HyperOpt tuning | **0.977** |

## What I learned

- **More features did not help.** TSFEL (over 1,200 features), biomechanical and recording-relative features were all tested. None passed the rule I had set beforehand: fewer errors both on average over 5 seeds and in leave-one-subject-out.
- **The errors come from people, not from missing features.** All 3 misclassified recordings belong to 2 subjects who performed the exercises atypically. The other 20 subjects were classified perfectly.
- **The thigh sensor matters most.** Shuffling its features costs 0.61 of macro F1, against 0.38 for the wrist. The order was the same for all 22 subjects.

![Drop in macro F1 when each group of features is shuffled](figures/group_importance.png)

## Limits

- The model relies on sensor orientation, so a rotated or badly placed sensor would probably hurt it.
- 22 subjects is a small sample, and atypical movement is where the model fails.
- It recognises which exercise is done, not whether it is done well. It is not a medical device.

## Repository

| Path | Content |
|---|---|
| `track1_pipeline.ipynb` | Final notebook with its outputs (in French) |
| `track1_pipeline.py` | The same pipeline as a script |
| `figures/` | Figures used in this README |

The notebook mentions some side scripts in `experiments/`. They are not included here.

## Running it

The challenge data is not included, because it belongs to the organisers. If you have access to it, place it in `data/`:

```
data/
  train/metadata.csv
  train/wrist/*.csv
  train/thigh/*.csv
  test/windows.csv
  test/wrist/*.csv
  test/thigh/*.csv
  sample_submission.csv
```

Then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-lock.txt
jupyter notebook track1_pipeline.ipynb
```

A full run takes about 1 h 30, including 53 minutes of HyperOpt search.

## Author

Oula El-Laabi, Université Internationale de Rabat
