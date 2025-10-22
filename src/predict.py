import argparse
import json
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import create_2dcnn
from dataset import SpeechEmotionDataset, collate_fn
from utils import load_checkpoint


class SERPredictor:
    """
    Speech Emotion Recognition Predictor
    """
    def __init__(self, model_path, config_path="config.json"):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model
            config_path: Path to model config
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load config if provided
        self.config = None
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        
        # Initialize model
        self.model = self._load_model(model_path)
        print("Model loaded successfully")
    
    def _load_model(self, model_path):
        """Load the trained model"""
        # Create model with default or config parameters
        if self.config:
            model_params = self.config['model']
        else:
            # Default parameters
            model_params = {
                'input_dim': 26,
                'hidden_dim': 256,
                'dropout': 0.3
            }
        
        model = create_2dcnn(**model_params).to(self.device)
        
        # Load weights
        if model_path.endswith('model.pth'):
            # Just state dict
            state_dict = torch.load(model_path, map_location=self.device)
            model.load_state_dict(state_dict)
        else:
            # Full checkpoint
            checkpoint = load_checkpoint(model_path, map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        model.eval()
        return model
    
    def predict_batch(self, features_batch, lengths_batch):
        """
        Predict emotions for a batch of samples
        
        Args:
            features_batch: Tensor of shape (batch_size, max_seq_len, input_dim)
            lengths_batch: Tensor of actual sequence lengths
        
        Returns:
            valence_preds: Binary valence predictions
            activation_preds: Binary activation predictions
            attention_weights: Attention weights for interpretability
        """
        with torch.no_grad():
            features_batch = features_batch.to(self.device)
            lengths_batch = lengths_batch.to(self.device)
            
            # Forward pass
            valence_logits, activation_logits, attention_weights = self.model(features_batch, lengths_batch)
            
            # Convert to binary predictions
            valence_preds = (valence_logits.squeeze() > 0.5).cpu().numpy()
            activation_preds = (activation_logits.squeeze() > 0.5).cpu().numpy()
            
            # Get probabilities for confidence
            valence_probs = valence_logits.squeeze().cpu().numpy()
            activation_probs = activation_logits.squeeze().cpu().numpy()
            
            return valence_preds, activation_preds, valence_probs, activation_probs, attention_weights.cpu().numpy()
    
    def predict_dataset(self, test_dataset, batch_size=128, num_workers=4):
        """
        Predict emotions for entire dataset
        
        Args:
            test_dataset: SpeechEmotionDataset instance
            batch_size: Batch size for inference
            num_workers: Number of workers for data loading
        
        Returns:
            predictions: Dictionary with sample IDs and predictions
        """
        # Create data loader
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=True
        )
        
        predictions = {}
        all_attention_weights = {}
        ground_truth = {}  # Store ground truth if available
        
        print("Generating predictions...")
        for batch in tqdm(test_loader, desc="Processing batches"):
            # Get batch data
            sample_ids = batch['ids']
            features = batch['features']
            lengths = batch['lengths']
            
            # Check if labels are available
            has_labels = 'valence' in batch
            if has_labels:
                true_valence = batch['valence'].numpy()
                true_activation = batch['activation'].numpy()
            
            # Make predictions
            valence_preds, activation_preds, valence_probs, activation_probs, attention_weights = \
                self.predict_batch(features, lengths)
            
            # Store predictions
            for i, sample_id in enumerate(sample_ids):
                predictions[sample_id] = {
                    'valence': int(valence_preds[i]) if valence_preds.ndim > 0 else int(valence_preds),
                    'activation': int(activation_preds[i]) if activation_preds.ndim > 0 else int(activation_preds),
                    'valence_prob': float(valence_probs[i]) if valence_probs.ndim > 0 else float(valence_probs),
                    'activation_prob': float(activation_probs[i]) if activation_probs.ndim > 0 else float(activation_probs)
                }
                
                # Store ground truth if available
                if has_labels:
                    ground_truth[sample_id] = {
                        'valence': int(true_valence[i]),
                        'activation': int(true_activation[i])
                    }
                
                # Store attention weights for interpretability
                all_attention_weights[sample_id] = attention_weights[i].tolist() if attention_weights.ndim > 1 else attention_weights.tolist()
        
        return predictions, all_attention_weights, ground_truth if ground_truth else None
    
    def evaluate_predictions(self, predictions, ground_truth, output_dir="logs"):
        """
        Evaluate predictions against ground truth and generate analysis
        
        Args:
            predictions: Dictionary with predictions
            ground_truth: Dictionary with true labels
            output_dir: Directory to save analysis
        """
        from sklearn.metrics import (
            accuracy_score, precision_recall_fscore_support,
            confusion_matrix, classification_report
        )
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Align predictions and ground truth
        y_true_valence = []
        y_pred_valence = []
        y_true_activation = []
        y_pred_activation = []
        y_true_emotion = []
        y_pred_emotion = []
        
        for sample_id in predictions:
            if sample_id in ground_truth:
                y_true_valence.append(ground_truth[sample_id]['valence'])
                y_pred_valence.append(predictions[sample_id]['valence'])
                y_true_activation.append(ground_truth[sample_id]['activation'])
                y_pred_activation.append(predictions[sample_id]['activation'])
                
                # Emotion class (4-class)
                true_emotion = f"{ground_truth[sample_id]['valence']}{ground_truth[sample_id]['activation']}"
                pred_emotion = f"{predictions[sample_id]['valence']}{predictions[sample_id]['activation']}"
                y_true_emotion.append(true_emotion)
                y_pred_emotion.append(pred_emotion)
        
        # Compute metrics
        valence_acc = accuracy_score(y_true_valence, y_pred_valence)
        activation_acc = accuracy_score(y_true_activation, y_pred_activation)
        overall_acc = (valence_acc + activation_acc) / 2
        emotion_acc = accuracy_score(y_true_emotion, y_pred_emotion)
        
        val_precision, val_recall, val_f1, _ = precision_recall_fscore_support(
            y_true_valence, y_pred_valence, average='binary'
        )
        act_precision, act_recall, act_f1, _ = precision_recall_fscore_support(
            y_true_activation, y_pred_activation, average='binary'
        )
        
        # Print results
        print("\n" + "="*60)
        print("PREDICTION PERFORMANCE ANALYSIS")
        print("="*60)
        
        print(f"\n📊 OVERALL PERFORMANCE")
        print(f"  Overall Accuracy: {overall_acc:.4f}")
        print(f"  Emotion Class Accuracy: {emotion_acc:.4f}")
        print(f"  Total Samples: {len(y_true_valence)}")
        
        print(f"\n💭 VALENCE DIMENSION (Negative/Positive)")
        print(f"  Accuracy:  {valence_acc:.4f}")
        print(f"  Precision: {val_precision:.4f}")
        print(f"  Recall:    {val_recall:.4f}")
        print(f"  F1-Score:  {val_f1:.4f}")
        
        print(f"\n⚡ ACTIVATION DIMENSION (Passive/Active)")
        print(f"  Accuracy:  {activation_acc:.4f}")
        print(f"  Precision: {act_precision:.4f}")
        print(f"  Recall:    {act_recall:.4f}")
        print(f"  F1-Score:  {act_f1:.4f}")
        
        # Per-class performance
        print(f"\n🎭 PER-CLASS PERFORMANCE")
        emotion_names = {'00': 'Sadness (0,0)', '01': 'Anger (0,1)', 
                        '10': 'Pleasure (1,0)', '11': 'Joy (1,1)'}
        
        emotion_report = classification_report(y_true_emotion, y_pred_emotion, 
                                              target_names=[emotion_names[k] for k in sorted(emotion_names.keys())],
                                              output_dict=True)
        
        for emotion_code in sorted(emotion_names.keys()):
            name = emotion_names[emotion_code]
            metrics = emotion_report[name]
            print(f"  {name:20s} - Acc: {metrics['precision']:.3f}, F1: {metrics['f1-score']:.3f}, Support: {int(metrics['support'])}")
        
        # Confusion matrices
        print(f"\n📈 Generating confusion matrices...")
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Valence confusion matrix
        val_cm = confusion_matrix(y_true_valence, y_pred_valence)
        sns.heatmap(val_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        axes[0].set_title(f'Valence Confusion Matrix\nAccuracy: {valence_acc:.3f}')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Activation confusion matrix
        act_cm = confusion_matrix(y_true_activation, y_pred_activation)
        sns.heatmap(act_cm, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                   xticklabels=['Passive', 'Active'],
                   yticklabels=['Passive', 'Active'])
        axes[1].set_title(f'Activation Confusion Matrix\nAccuracy: {activation_acc:.3f}')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        
        # Emotion confusion matrix
        emotion_mapping = {'00': 0, '01': 1, '10': 2, '11': 3}
        y_true_emotion_num = [emotion_mapping[e] for e in y_true_emotion]
        y_pred_emotion_num = [emotion_mapping[e] for e in y_pred_emotion]
        emo_cm = confusion_matrix(y_true_emotion_num, y_pred_emotion_num)
        
        emotion_labels = ['Sadness\n(0,0)', 'Anger\n(0,1)', 'Pleasure\n(1,0)', 'Joy\n(1,1)']
        sns.heatmap(emo_cm, annot=True, fmt='d', cmap='Purples', ax=axes[2],
                   xticklabels=emotion_labels, yticklabels=emotion_labels)
        axes[2].set_title(f'Emotion Class Confusion Matrix\nAccuracy: {emotion_acc:.3f}')
        axes[2].set_xlabel('Predicted')
        axes[2].set_ylabel('Actual')
        
        plt.tight_layout()
        cm_path = os.path.join(output_dir, 'confusion_matrices_test.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved to: {cm_path}")
        
        # Save detailed report
        report = {
            'overall_metrics': {
                'overall_accuracy': float(overall_acc),
                'emotion_class_accuracy': float(emotion_acc),
                'total_samples': len(y_true_valence)
            },
            'valence_metrics': {
                'accuracy': float(valence_acc),
                'precision': float(val_precision),
                'recall': float(val_recall),
                'f1_score': float(val_f1)
            },
            'activation_metrics': {
                'accuracy': float(activation_acc),
                'precision': float(act_precision),
                'recall': float(act_recall),
                'f1_score': float(act_f1)
            },
            'per_class_metrics': {
                name: {
                    'precision': emotion_report[name]['precision'],
                    'recall': emotion_report[name]['recall'],
                    'f1_score': emotion_report[name]['f1-score'],
                    'support': int(emotion_report[name]['support'])
                }
                for emotion_code in sorted(emotion_names.keys())
                for name in [emotion_names[emotion_code]]
            }
        }
        
        report_path = os.path.join(output_dir, 'test_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n💾 Performance report saved to: {report_path}")
        print("="*60)
        
        return report
    
    
    def analyze_predictions(self, predictions):
        """
        Analyze prediction distribution
        
        Args:
            predictions: Dictionary with predictions
        """
        valence_counts = [0, 0]
        activation_counts = [0, 0]
        emotion_combinations = {'00': 0, '01': 0, '10': 0, '11': 0}
        
        confidence_stats = {
            'valence_probs': [],
            'activation_probs': []
        }
        
        for pred in predictions.values():
            valence = pred['valence']
            activation = pred['activation']
            
            valence_counts[valence] += 1
            activation_counts[activation] += 1
            
            combo = f"{valence}{activation}"
            emotion_combinations[combo] += 1
            
            if 'valence_prob' in pred:
                confidence_stats['valence_probs'].append(pred['valence_prob'])
                confidence_stats['activation_probs'].append(pred['activation_prob'])
        
        total_samples = len(predictions)
        
        print(f"\nPrediction Analysis:")
        print(f"Total samples: {total_samples}")
        print(f"\nValence Distribution:")
        print(f"  Negative (0): {valence_counts[0]} ({valence_counts[0]/total_samples*100:.1f}%)")
        print(f"  Positive (1): {valence_counts[1]} ({valence_counts[1]/total_samples*100:.1f}%)")
        
        print(f"\nActivation Distribution:")
        print(f"  Passive (0): {activation_counts[0]} ({activation_counts[0]/total_samples*100:.1f}%)")
        print(f"  Active (1): {activation_counts[1]} ({activation_counts[1]/total_samples*100:.1f}%)")
        
        print(f"\nEmotion Class Distribution:")
        print(f"  Sadness (0,0): {emotion_combinations['00']} ({emotion_combinations['00']/total_samples*100:.1f}%)")
        print(f"  Anger (0,1): {emotion_combinations['01']} ({emotion_combinations['01']/total_samples*100:.1f}%)")
        print(f"  Pleasure (1,0): {emotion_combinations['10']} ({emotion_combinations['10']/total_samples*100:.1f}%)")
        print(f"  Joy (1,1): {emotion_combinations['11']} ({emotion_combinations['11']/total_samples*100:.1f}%)")
        
        if confidence_stats['valence_probs']:
            print(f"\nPrediction Confidence:")
            print(f"  Valence - Mean: {np.mean(confidence_stats['valence_probs']):.3f}, Std: {np.std(confidence_stats['valence_probs']):.3f}")
            print(f"  Activation - Mean: {np.mean(confidence_stats['activation_probs']):.3f}, Std: {np.std(confidence_stats['activation_probs']):.3f}")



def main():
    parser = argparse.ArgumentParser(description='Generate predictions for Speech Emotion Recognition')
    parser.add_argument('--model', type=str, default="models/best_model.pth", help='Path to trained model')
    parser.add_argument('--input', type=str, default="dataset/test.json", help='Path to test data JSON file')
    parser.add_argument('--output', type=str, default="logs/", help='Path to save predictions')
    parser.add_argument('--config', type=str, default="config.json", help='Path to model config file')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for inference')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for data loading')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate performance if labels available')
    parser.add_argument('--analysis_dir', type=str, default='logs/', help='Directory to save performance analysis')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = SERPredictor(
        model_path=args.model,
        config_path=args.config,
    )
    
    test_dataset = SpeechEmotionDataset(data_path=args.input)
    
    print(f"Loaded test dataset with {len(test_dataset)} samples")

    
    # Generate predictions
    predictions, attention_weights, ground_truth = predictor.predict_dataset(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Analyze prediction distribution
    predictor.evaluate_predictions(predictions=predictions, ground_truth=ground_truth)
    
    
    print("\n✅ Prediction completed successfully!")


if __name__ == "__main__":
    main()