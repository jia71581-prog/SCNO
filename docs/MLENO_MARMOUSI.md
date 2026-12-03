# MLENO on the 2 s Marmousi experiment

The W96 operator combines a recurrent macro-step trunk with four frequency-band corrections. This implementation predicts 401 pressure frames on the native 201 × 201 grid at 10 m spatial spacing and 5 ms time spacing. The acoustic inversion uses the same pressure operator and a linear B5 receiver readout.

Use Linux with PyTorch and NumPy. The training helpers also use SciPy. The published Revolve configuration uses a CUDA PyTorch build with BF16 support and PyRevolve 2.2.7. Install the selected PyTorch build first.

~~~bash
python -m pip install numpy scipy
python -m pip install pyrevolve==2.2.7 contexttimer==0.3.3  # Revolve only
python run.py check
~~~

## Predict pressure

Supply the checkpoint and an NPZ with a 201 × 201 velocity array in m/s under `velocity`, a five-element `source` array with `(x_m, z_m, frequency_hz, delay_s, amplitude)`, and the pressure normalization in Pa under `scale`. The script writes a `[time, z, x]` array in Pa. Use `--reference` with a full-pressure NPY on the same grid to score the prediction.

~~~bash
python run.py run mleno-marmousi-forward -- \
  --input shot_input.npz --checkpoint "$E600" --device cpu \
  --pressure pressure.npy --receipt forward.json
~~~

The default checksum identifies E600 as `e74a1db4c93c7471841223357206d7722223f2669571fca6056aad382cf49141`. Supply `--checkpoint-sha256` with the recorded digest when replaying an instance checkpoint such as FT600 or FT800. These checkpoints were fitted to the registered shot 19. The independently trained E100 → FT400 working-draft model has its own lineage.

## Pretraining and shot-19 adaptation

Set `MLENO_TRAIN_DATA` to the registered corpus root with `manifests/two_model_validation_20261123_v1.json`, the acquisition and model files, and the pressure and B5 targets referenced by the manifest. The W96 Stage 2 launcher uses the original A800 recipe and takes the Stage 1 E100 EMA checkpoint as its initializer. Set `STOP_AT_UNIX` to the training job's wall-time deadline in Unix seconds.

For a relocated copy of the corpus, set `MLENO_RECORDED_ROOT` to the project-data prefix recorded in the manifests and `MLENO_LOCAL_ROOT` to its new location. Keep the relative directory layout and the original manifest files so the recorded checksums still bind the training split.

~~~bash
export MLENO_TRAIN_DATA=/path/to/registered-corpus
bash forward/mleno/marmousi/run_pretrain.sh runs/mleno-w96 "$E100" \
  --stop-at-unix "$STOP_AT_UNIX" --auto-resume
python run.py run mleno-marmousi-pretrain -- --help
~~~

For the E600 → FT800 single-shot fit, the assets directory contains `shot_input.npz`, `reference_pressure.npy` (`401 × 201 × 201`), `reference_b5.npy` (`401 × 201`), `b5_matrix.npy` (`804 × 201`), and `input_hashes.json` mapping those filenames and `e600.pt` to SHA-256 digests. The training script takes the E600 checkpoint separately and stores resumable state in the output directory.

~~~bash
python run.py run mleno-shot19-ft800 -- \
  --assets "$SHOT19_ASSETS" --checkpoint "$E600" --output runs/shot19-ft800
~~~

The FT600 workflow resumes the separate 400-to-600 branch with its own recorded schedule. Point `--original` at a directory containing `input_hashes.json`, `shot_input.npz`, `reference_pressure.npy`, `e600.pt`, and `shot18_step400.pt`. For the registered panel ablation, `mleno-marmousi-ablations` uses `MLENO_TRAIN_DATA` and takes a `--work-dir` with `w96_singleband_BEST_EMA.pt`, `mb_legacy4s_BEST_EMA.pt`, and `BEST_EMA.pt`.

## Frozen E600 inversion

Supply the registered `acquisition_contract.json`, `source_parameters.npy`, `receiver_support_indices.npy`, `receiver_support_weights.npy`, and observed `receivers.npy`. The three acquisition arrays can be under `shared/`. The registered B5 file may also be under `models/test_E_exact_marmousi/receivers.npy`. It is stored in Pa and indexed by shot, time and receiver. The FWI driver verifies its SHA-256 and uses the first 401 frames. Both velocity NPY files have shape `201 × 201` and use m/s. The true model is used for diagnostic metrics.

On a 24 GiB CUDA card, this command selects the registered one-update, 38-shot Revolve setting. Use 4 slots for the lower-memory version of that rollout. The driver also supports 12-shot optimization with 26 held-out shots through `--shots 12 --batch 1 --recompute --fft`.

~~~bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python run.py run mleno-e600-fwi -- \
  --checkpoint "$E600" --dataset "$B5_DATASET" --truth "$TRUTH" --initial "$INITIAL" \
  --output runs/e600-revolve --device cuda --cuda-fraction 0.8361 --threads 4 \
  --shots 38 --batch 38 --steps 1 --initial-step-mps 200 --max-step-mps 400 \
  --line-search-trials 10 --tv 0.10 --fft \
  --revolve-slots 7 --revolve-bf16 --revolve-spectral tensorcore --revolve-remat pointwise
~~~

The inversion writes `summary.json`, `latest_velocity.npy`, and the terminal `result.npz`. `--probe` runs the directional-derivative check.

## Experimental B5 calibration

`mleno-e600-calibrate --phase calibrate` fits the E600 trunk and band pressure readouts to supplied LWC8–4 B5 examples. Pass the four frozen E600 inputs shown above plus `--root`. Under `<root>/labels`, supply `models.npz` keyed by model ID with one 201 × 201 velocity field in m/s per key, and a `<model ID>.npy` array of shape `38 × 401 × 201` containing LWC8–4 B5 pressures in Pa for each model. `manifest.json` lists `state` (`"complete"`), `shots` (`38`), `training_centers` (model IDs), `training_pairs` (pairs of perturbation IDs) and `scoring_split` (separate validation pairs). Use the same source ordering and acquisition operator for all labels.

`mleno-e600-calibrate --phase fwi` uses the calibrated readouts and all 38 observed shots. `mleno-e600-defect-fwi` uses the same inputs and calibration receipt, fits the differentiable velocity-dependent residual on the training models, selects the kernel on the validation models, and launches the separate 38-shot inversion. Calibration labels are generated on velocity perturbations around starting models. The target velocity and its observations are used for diagnostic scoring and inversion.
