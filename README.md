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