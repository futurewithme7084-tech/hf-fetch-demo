# Hugging Face Model Fetch Demo

This project downloads the GPT-2 model from Hugging Face,
generates a short piece of text with it, and shows how to
freeze the model parameters.

## Requirements
- Python 3.9 or higher
- Internet connection (for the first download)

## How to run
1. Create and activate a virtual environment
2. Install the libraries: `pip install -r requirements.txt`
3. Run the script: `python fetch_model.py`

## What the script does
1. Downloads GPT-2 from Hugging Face
2. Loads the tokenizer and the model
3. Prints the total number of parameters
4. Generates text from a sample prompt
5. Freezes all parameters and prints the trainable count (0)

## Part 2: Forecasting experiments on ETTh1

Files:
- `common.py`: data download, time-order split, windowing, MSE/MAE
- `patchtst.py`: naive baselines and PatchTST trained from scratch
- `moment.py`: pre-trained MOMENT-small, only the forecasting head trained

Setup: input 512 hours, predict next 96 hours, split 8640/2880/2880 in time order,
normalization from training data only, one seed, Colab T4 GPU. Metrics on normalized data.

### Results

| Model | Trainable params | Test MSE | Test MAE |
|---|---|---|---|
| Naive (last value) | 0 | 1.2944 | 0.7132 |
| Naive (last 24h) | 0 | 0.5122 | 0.4333 |
| PatchTST (scratch, 5 epochs) | 412,000 | 0.4537 | 0.4597 |
| MOMENT-small (head only, lr 1e-3, 5 epochs) | 3,145,824 | 0.9605 | 0.6612 |

### Observations
- PatchTST beats both naive baselines.
- MOMENT with only the head trained is worse than the 24h naive baseline in this run.
  Its validation loss was unstable across epochs (1.37, 1.29, 1.19, 1.31, 1.39), so the
  learning rate probably needs tuning. This has not been tested yet.
- Trainable parameters of MOMENT (3,145,824) match a linear head of
  64 patches x 512 hidden x 96 outputs + 96 bias, which confirms the encoder was frozen.

### Limitations
One seed, 5 epochs, no hyperparameter tuning, MOMENT-small only.
Validation MSE is much higher than test MSE for PatchTST; the cause was not investigated.

### Next steps
Tune the MOMENT learning rate, train longer, run 3 seeds, add Time-LLM.