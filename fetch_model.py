from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "openai-community/gpt2"

# Step 1: Download the model files from Hugging Face
path = snapshot_download(repo_id=model_name, local_dir="./downloaded_model")
print("Model downloaded at:", path)

# Step 2: Load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Step 3: Use GPU if available, otherwise CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print("Running on:", device)

# Step 4: Count the total number of parameters
total = sum(p.numel() for p in model.parameters())
print("Total parameters:", total)

# Step 5: Generate some text to check that the model works
text = "Time series forecasting is"
inputs = tokenizer(text, return_tensors="pt").to(device)
output = model.generate(**inputs, max_new_tokens=30, pad_token_id=tokenizer.eos_token_id)
print("Generated text:", tokenizer.decode(output[0], skip_special_tokens=True))

# Step 6: Freeze the model (no weights will be updated during training)
for p in model.parameters():
    p.requires_grad = False

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Trainable parameters after freezing:", trainable)