import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


class SpeechEmotionDataset(Dataset):
    """
    Dataset class for Speech Emotion Recognition
    """
    def __init__(self, data_path=None, data_dict=None):
        """
        Initialize dataset
        
        Args:
            data_path: Path to JSON file containing the data
            data_dict: Dictionary containing the data (alternative to data_path)
            transform: Optional transform to be applied to features
        """
        if data_path is not None:
            with open(data_path, 'r') as f:
                self.data = json.load(f)
        elif data_dict is not None:
            self.data = data_dict
        else:
            raise ValueError("Either data_path or data_dict must be provided")
        
        self.sample_ids = list(self.data.keys())
        
        print(f"Loaded {len(self.sample_ids)} samples")
    
    def __len__(self):
        return len(self.sample_ids)
    
    def __getitem__(self, idx):
        """
        Get a sample from the dataset
        
        Returns:
            sample: Dictionary containing features and labels (if available)
        """
        sample_id = self.sample_ids[idx]
        sample_data = self.data[sample_id]
        
        # Extract features
        features = np.array(sample_data['features'], dtype=np.float32)
        
        sample = {
            'id': sample_id,
            'features': torch.tensor(features, dtype=torch.float32),
            'length': len(features),
            'valence': torch.tensor(sample_data['valence'], dtype=torch.float32),
            'activation': torch.tensor(sample_data['activation'], dtype=torch.float32)
        }
        
        return sample


def collate_fn(batch):
    """
    Custom collate function to handle variable-length sequences
    
    Args:
        batch: List of samples from the dataset
    
    Returns:
        Padded batch ready for model input
    """
    # Extract components
    ids = [sample['id'] for sample in batch]
    features = [sample['features'] for sample in batch]
    lengths = torch.tensor([sample['length'] for sample in batch], dtype=torch.long)
    
    # Pad sequences
    padded_features = pad_sequence(features, batch_first=True, padding_value=0.0)
    
    batch_dict = {
        'ids': ids,
        'features': padded_features,
        'lengths': lengths
    }
    
    # Add labels if available
    if 'valence' in batch[0]:
        valence = torch.stack([sample['valence'] for sample in batch])
        activation = torch.stack([sample['activation'] for sample in batch])
        batch_dict['valence'] = valence
        batch_dict['activation'] = activation
    
    return batch_dict


def create_dataloaders(train_dataset, val_dataset, batch_size_train, batch_size_val, num_workers=4):
    """
    Create data loaders for training and validation
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        batch_size: Batch size
        num_workers: Number of worker processes for data loading
    
    Returns:
        train_loader, val_loader
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size_val,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test the dataset
    print("Testing dataset functionality...")
    
    # Create dummy data for testing
    dummy_data = {
        "0": {
            "valence": 0,
            "activation": 1,
            "features": [[1.0] * 26 for _ in range(10)]
        },
        "1": {
            "valence": 1,
            "activation": 1,
            "features": [[2.0] * 26 for _ in range(15)]
        },
        "2": {
            "valence": 1,
            "activation": 0,
            "features": [[0.5] * 26 for _ in range(8)]
        }
    }
    
    # Test dataset creation
    dataset = SpeechEmotionDataset(data_dict=dummy_data)

    # Test data loader
    dataloader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)
    
    for batch in dataloader:
        print(f"\nBatch test:")
        print(f"Features shape: {batch['features'].shape}")
        print(f"Lengths: {batch['lengths']}")
        print(f"Valence: {batch['valence']}")
        print(f"Activation: {batch['activation']}")
        break
    
    print("Dataset test completed successfully!")