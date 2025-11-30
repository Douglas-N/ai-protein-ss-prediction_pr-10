import argparse
import os
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from dataset import ProteinDataset
from model import ProteinSSModel
import yaml

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/config.yaml')
    parser.add_argument('--model_dir', type=str, default=os.environ.get('SM_MODEL_DIR', '/opt/ml/model'))
    parser.add_argument('--data_dir', type=str, default=os.environ.get('SM_CHANNEL_TRAIN', 'data'))
    return parser.parse_args()

def main():
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)

    dataset = ProteinDataset(split='train')
    dataloader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ProteinSSModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

    for epoch in range(config['epochs']):
        for batch in dataloader:
            seq = torch.randint(0, 20, (len(batch['sequence']), 512)).to(device)
            label = torch.randint(0, 3, (len(batch['label']),)).to(device)
            optimizer.zero_grad()
            outputs = model(seq)
            loss = criterion(outputs, label)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1} Loss: {loss.item()}")

    os.makedirs(args.model_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.model_dir, 'model.pth'))
    print(f'Model saved to {args.model_dir}')

if __name__ == '__main__':
    main()
