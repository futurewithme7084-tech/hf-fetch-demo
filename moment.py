import torch
from momentfm import MOMENTPipeline
from common import load_data, mse_mae, HORIZON

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

(Xtr, Ytr), (Xva, Yva), (Xte, Yte) = load_data()

# Load pre-trained MOMENT from Hugging Face, keep the big part frozen
model = MOMENTPipeline.from_pretrained(
    "AutonLab/MOMENT-1-small",
    model_kwargs={
        "task_name": "forecasting",
        "forecast_horizon": HORIZON,
        "freeze_encoder": True,
        "freeze_embedder": True,
        "freeze_head": False,
    },
)
model.init()
model.to(device)
print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
loss_fn = torch.nn.MSELoss()


def to_moment(x):
    # MOMENT wants (batch, channels, time), our data is (batch, time, channels)
    return x.permute(0, 2, 1).to(device)


def predict(X):
    model.eval()
    outputs = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            out = model(x_enc=to_moment(X[i:i + 32])).forecast
            outputs.append(out.permute(0, 2, 1).cpu())
    return torch.cat(outputs)


EPOCHS = 5
for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(Xtr))
    for i in range(0, len(order), 16):
        idx = order[i:i + 16]
        pred = model(x_enc=to_moment(Xtr[idx])).forecast
        loss = loss_fn(pred, to_moment(Ytr[idx]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    val_mse, _ = mse_mae(predict(Xva), Yva)
    print("epoch", epoch + 1, "val MSE %.4f" % val_mse)

print("MOMENT               MSE %.4f  MAE %.4f" % mse_mae(predict(Xte), Yte))