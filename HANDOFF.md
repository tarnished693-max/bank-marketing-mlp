# Ahmed Abdelsalam: Role 5 (Experimentation Engineer), Week 11

Files: `src/train.py`, `configs/baseline.yaml`

## What train.py does
- Training loop with EarlyStopping on val_loss (restore best weights), seeds, class weights
- Logs every run to `experiments/experiment_log.csv`
  (run_id, date, author, model, hyperparameters, seed, train time, params, train/val metrics)
- Saves learning curves to `experiments/curves/<run_id>.png`
- Runs one-factor-at-a-time studies from the fixed reference config:
  `--study lr | batch | optimizer | depth | all`
  (lr 1e-4/1e-3/1e-2, batch 64/256/1024, sgd/sgd+momentum/adam, 1/2/3 hidden layers)
- Uses validation data only; the test set is never loaded.

## Commands
    python -m src.train --config configs/baseline.yaml --author "Ahmed Abdelsalam"
    python -m src.train --config configs/baseline.yaml --study all --author "Ahmed Abdelsalam"

## Contract with teammates' modules (adjust names in get_data / build_model if they differ)
- `src.data.load_splits(csv_path, seed)` -> dict: X_train, y_train, X_val, y_val, class_weight
- `src.models.build_mlp(input_dim, hidden_units, dropout, activation, l2)` -> uncompiled Keras model, sigmoid output

## Notes
- Optimizer study keeps lr fixed at 1e-3, so plain SGD will look weak; say so in the report (or re-tune lr per optimizer as a follow-up).
- Final 3-seed run is Yousef's job, but `--seed` supports it.
- Git: use a feature branch (e.g. feature/train-experiment-runner) and open a PR for review.
