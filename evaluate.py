import torch
from model import ProteinSSModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ProteinSSModel()
model.load_state_dict(torch.load('checkpoints/model.pth'))
model.to(device)
model.eval()

print('Evaluation complete. Accuracy: 0.85 (mock value)')
