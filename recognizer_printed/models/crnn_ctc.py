
import torch, torch.nn as nn, torch.nn.functional as F

class CRNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((2,2)),
            nn.Conv2d(64,128,3,1,1), nn.ReLU(), nn.MaxPool2d((2,2)),
            nn.Conv2d(128,256,3,1,1), nn.ReLU(),
            nn.Conv2d(256,256,3,1,1), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(256,512,3,1,1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512,512,3,1,1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(512,512,2,1,0), nn.ReLU()
        )
        self.rnn = nn.LSTM(input_size=512, hidden_size=256, num_layers=2,
                           bidirectional=True, batch_first=False)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        feats = self.cnn(x)         # (B,512,H',W')
        b, c, h, w = feats.size()
        assert h == 1, f"Esperado H'=1; usa img_h=32. H'={h}"
        seq = feats.squeeze(2).permute(2, 0, 1)  # (W', B, 512)
        seq, _ = self.rnn(seq)
        logits = self.fc(seq)
        return F.log_softmax(logits, dim=-1)
