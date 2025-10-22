import argparse
import json
import numpy as np
from sklearn.model_selection import train_test_split
import os


class DataSplitter:
    """
    Split all.json into train, validation, and test sets
    """
    
    def __init__(self, input_path="all.json", output_dir="data"):
        """
        Initialize data splitter
        
        Args:
            input_path: Path to all.json file
            output_dir: Directory to save split files
        """
        self.input_path = input_path
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Loading data from {input_path}...")
        with open(input_path, 'r') as f:
            self.data = json.load(f)
        
        print(f"Loaded {len(self.data)} instances")
        
        # Analyze data
        self.analyze_data()
    
    def analyze_data(self):
        """Analyze the dataset distribution"""
        valence_counts = [0, 0]
        activation_counts = [0, 0]
        emotion_counts = {'00': 0, '01': 0, '10': 0, '11': 0}
        sequence_lengths = []
        
        for sample_id, sample in self.data.items():
            valence = sample['valence']
            activation = sample['activation']
            
            valence_counts[valence] += 1
            activation_counts[activation] += 1
            
            emotion = f"{valence}{activation}"
            emotion_counts[emotion] += 1
            
            sequence_lengths.append(len(sample['features']))
        
        print("\n" + "="*60)
        print("DATASET ANALYSIS")
        print("="*60)
        
        print(f"\nTotal samples: {len(self.data)}")
        
        print(f"\nValence Distribution:")
        print(f"  Negative (0): {valence_counts[0]} ({valence_counts[0]/len(self.data)*100:.1f}%)")
        print(f"  Positive (1): {valence_counts[1]} ({valence_counts[1]/len(self.data)*100:.1f}%)")
        
        print(f"\nActivation Distribution:")
        print(f"  Passive (0): {activation_counts[0]} ({activation_counts[0]/len(self.data)*100:.1f}%)")
        print(f"  Active (1): {activation_counts[1]} ({activation_counts[1]/len(self.data)*100:.1f}%)")
        
        print(f"\nEmotion Class Distribution:")
        print(f"  Sadness (0,0): {emotion_counts['00']} ({emotion_counts['00']/len(self.data)*100:.1f}%)")
        print(f"  Anger (0,1): {emotion_counts['01']} ({emotion_counts['01']/len(self.data)*100:.1f}%)")
        print(f"  Pleasure (1,0): {emotion_counts['10']} ({emotion_counts['10']/len(self.data)*100:.1f}%)")
        print(f"  Joy (1,1): {emotion_counts['11']} ({emotion_counts['11']/len(self.data)*100:.1f}%)")
        
        print(f"\nSequence Length Statistics:")
        print(f"  Min: {min(sequence_lengths)}")
        print(f"  Max: {max(sequence_lengths)}")
        print(f"  Mean: {np.mean(sequence_lengths):.2f}")
        print(f"  Median: {np.median(sequence_lengths):.2f}")
        print(f"  Std: {np.std(sequence_lengths):.2f}")
    
    def split_data(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, 
                   random_state=42, stratify=True):
        """
        Split data into train, validation, and test sets
        
        Args:
            train_ratio: Proportion for training (default: 0.7 = 70%)
            val_ratio: Proportion for validation (default: 0.15 = 15%)
            test_ratio: Proportion for test (default: 0.15 = 15%)
            random_state: Random seed for reproducibility
            stratify: Whether to maintain class distribution in splits
        
        Returns:
            train_data, val_data, test_data: Dictionaries of split data
        """
        # Validate ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        print(f"\n" + "="*60)
        print("SPLITTING DATA")
        print("="*60)
        print(f"Train: {train_ratio*100:.0f}%, Val: {val_ratio*100:.0f}%, Test: {test_ratio*100:.0f}%")
        
        # Get sample IDs and labels
        sample_ids = list(self.data.keys())
        
        # Create stratification labels (emotion class: 00, 01, 10, 11)
        if stratify:
            stratify_labels = [
                f"{self.data[id]['valence']}{self.data[id]['activation']}" 
                for id in sample_ids
            ]
        else:
            stratify_labels = None
        
        # First split: train + val vs test
        train_val_ids, test_ids = train_test_split(
            sample_ids,
            test_size=test_ratio,
            random_state=random_state,
            stratify=stratify_labels
        )
        
        # Second split: train vs val
        if stratify:
            train_val_labels = [
                f"{self.data[id]['valence']}{self.data[id]['activation']}" 
                for id in train_val_ids
            ]
        else:
            train_val_labels = None
        
        # Adjust val_ratio relative to train_val set
        relative_val_ratio = val_ratio / (train_ratio + val_ratio)
        
        train_ids, val_ids = train_test_split(
            train_val_ids,
            test_size=relative_val_ratio,
            random_state=random_state,
            stratify=train_val_labels
        )
        
        # Create data dictionaries
        train_data = {id: self.data[id] for id in train_ids}
        val_data = {id: self.data[id] for id in val_ids}
        test_data = {id: self.data[id] for id in test_ids}
        
        # Print split statistics
        print(f"\nSplit Results:")
        print(f"  Train: {len(train_data)} samples ({len(train_data)/len(self.data)*100:.1f}%)")
        print(f"  Val:   {len(val_data)} samples ({len(val_data)/len(self.data)*100:.1f}%)")
        print(f"  Test:  {len(test_data)} samples ({len(test_data)/len(self.data)*100:.1f}%)")
        
        # Verify class distribution in each split
        if stratify:
            self._verify_stratification(train_data, val_data, test_data)
        
        return train_data, val_data, test_data
    
    def _verify_stratification(self, train_data, val_data, test_data):
        """Verify that class distribution is maintained across splits"""
        print(f"\nClass Distribution Verification:")
        
        def get_distribution(data):
            emotion_counts = {'00': 0, '01': 0, '10': 0, '11': 0}
            for sample in data.values():
                emotion = f"{sample['valence']}{sample['activation']}"
                emotion_counts[emotion] += 1
            return emotion_counts
        
        train_dist = get_distribution(train_data)
        val_dist = get_distribution(val_data)
        test_dist = get_distribution(test_data)
        
        emotion_names = {
            '00': 'Sadness',
            '01': 'Anger',
            '10': 'Pleasure',
            '11': 'Joy'
        }
        
        print(f"\n{'Emotion':<12} {'Train %':<10} {'Val %':<10} {'Test %':<10}")
        print("-" * 45)
        
        for emotion_code, name in emotion_names.items():
            train_pct = train_dist[emotion_code] / len(train_data) * 100
            val_pct = val_dist[emotion_code] / len(val_data) * 100
            test_pct = test_dist[emotion_code] / len(test_data) * 100
            
            print(f"{name:<12} {train_pct:>8.1f}% {val_pct:>9.1f}% {test_pct:>9.1f}%")
    
    def save_splits(self, train_data, val_data, test_data, train_name="train.json", val_name="val.json", test_name="test.json"):
        """
        Save split data to separate JSON files
        
        Args:
            train_data, val_data, test_data: Split data dictionaries
            train_name, val_name, test_name: Output filenames
        """
        print(f"\n" + "="*60)
        print("SAVING SPLIT FILES")
        print("="*60)
        
        # Save train
        train_path = os.path.join(self.output_dir, train_name)
        with open(train_path, 'w') as f:
            json.dump(train_data, f, indent=2)
        print(f"✓ Train set saved: {train_path} ({len(train_data)} samples)")
        
        # Save val
        val_path = os.path.join(self.output_dir, val_name)
        with open(val_path, 'w') as f:
            json.dump(val_data, f, indent=2)
        print(f"✓ Val set saved: {val_path} ({len(val_data)} samples)")
        
        # Save test
        test_path = os.path.join(self.output_dir, test_name)
        with open(test_path, 'w') as f:
            json.dump(test_data, f, indent=2)
        print(f"✓ Test set saved: {test_path} ({len(test_data)} samples)")
        
        print(f"\nAll files saved to: {self.output_dir}/")
    
    def run(self, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_state=42, stratify=True):
        """
        Run complete splitting pipeline
        
        Args:
            train_ratio: Training set ratio (default: 0.8)
            val_ratio: Validation set ratio (default: 0.1)
            test_ratio: Test set ratio (default: 0.1)
            random_state: Random seed
            stratify: Maintain class distribution
        """
        # Split data
        train_data, val_data, test_data = self.split_data(
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_state=random_state,
            stratify=stratify
        )
        
        # Save splits
        self.save_splits(train_data, val_data, test_data)
        
        print(f"\n✅ Data splitting completed successfully!")
        print(f"\nYou can now use these files for training:")
        print(f"  python src/train.py --data_path dataset/train.json")


def main():
    parser = argparse.ArgumentParser(description='Split all.json into train/val/test sets')
    
    parser.add_argument('--input', type=str, default='./dataset/all.json',
                       help='Path to input JSON file (default: all.json)')
    parser.add_argument('--output_dir', type=str, default='dataset',
                       help='Output directory for split files (default: dataset/)')
    
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Training set ratio (default: 0.8)')
    parser.add_argument('--val_ratio', type=float, default=0.10,
                       help='Validation set ratio (default: 0.10)')
    parser.add_argument('--test_ratio', type=float, default=0.10,
                       help='Test set ratio (default: 0.10)')
    
    parser.add_argument('--random_state', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--no_stratify', action='store_true',
                       help='Disable stratified splitting')

    args = parser.parse_args()
    
    # Create splitter and run
    splitter = DataSplitter(input_path=args.input, output_dir=args.output_dir)
    
    splitter.run(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_state=args.random_state,
        stratify=not args.no_stratify,
    )


if __name__ == "__main__":
    main()