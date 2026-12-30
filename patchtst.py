import torch
from transformers import PatchTSTConfig, PatchTSTForPrediction
from common import load_data, mse_mae, CONTEXT, HORIZON

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

(Xtr, Ytr), (Xva, Yva), (Xte, Yte) = load_data()
channels = Xtr.shape[-1]

# ---- Baseline 1: repeat the last value ----
naive = Xte[:, -1:, :].repeat(1, HORIZON, 1)
print("Naive (last value)   MSE %.4f  MAE %.4f" % mse_mae(naive, Yte))

# ---- Baseline 2: repeat the last 24 hours ----
seasonal = Xte[:, -24:, :].repeat(1, HORIZON // 24, 1)
print("Naive (last 24h)     MSE %.4f  MAE %.4f" % mse_mae(seasonal, Yte))

# ---- PatchTST ----
config = PatchTSTConfig(
    num_input_channels=channels,
    context_length=CONTEXT,
    prediction_length=HORIZON,
    patch_length=16,
    patch_stride=8,
    d_model=128,
    num_hidden_layers=3,
    num_attention_heads=4,
    ffn_dim=256,
    dropout=0.2,
)
model = PatchTSTForPrediction(config).to(device)
print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)


def predict(X):
    model.eval()
    outputs = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            out = model(past_values=X[i:i + 64].to(device))
            outputs.append(out.prediction_outputs.cpu())
    return torch.cat(outputs)


EPOCHS = 5
for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(Xtr))
    for i in range(0, len(order), 16):
        idx = order[i:i + 16]
        out = model(past_values=Xtr[idx].to(device), future_values=Ytr[idx].to(device))
        optimizer.zero_grad()
        out.loss.backward()
        optimizer.step()
    val_mse, _ = mse_mae(predict(Xva), Yva)
    print("epoch", epoch + 1, "val MSE %.4f" % val_mse)

print("PatchTST             MSE %.4f  MAE %.4f" % mse_mae(predict(Xte), Yte))