from datasets import load_dataset
from torch.utils.data import Dataset

class ProteinDataset(Dataset):
    def __init__(self, split='train', max_length=512):
        self.dataset = load_dataset('Rostlab/prot_bert_bfd', split=split)
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        seq = self.dataset[idx]['sequence'][:self.max_length]
        label = self.dataset[idx]['secondary_structure']
        return {"sequence": seq, "label": label}
