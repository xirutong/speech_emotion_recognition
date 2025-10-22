import argparse
import json
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
from model import create_2dcnn
from dataset import create_dataloaders
from utils import set_seed, save_checkpoint,EarlyStopping
import numpy as np


class SERTrainer:
    """
    Speech Emotion Recognition Trainer
    """
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Set random seed for reproducibility
        set_seed(config['training']['random_seed'])
        
        # Create output directories
        self.create_directories()
        
        # Initialize model
        self.model = create_2dcnn(**config['model']).to(self.device)
        print(f"Model created with {sum(p.numel() for p in self.model.parameters())} parameters")
        
        # Initialize optimizer and scheduler
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=2, verbose=True
        )
        
        # Loss functions
        self.criterion = nn.BCELoss()
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config['training']['early_stopping_patience'],
            min_delta=config['training']['min_delta'],
            restore_best_weights=True,
            mode='max',
        )
        
        # Tensorboard logging
        self.writer = SummaryWriter(log_dir=self.config['paths']['tensorboard_dir'])
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_valence_acc': [],
            'train_activation_acc': [],
            'val_valence_acc': [],
            'val_activation_acc': []
        }
    
    def create_directories(self):
        """Create necessary directories"""
        for path_key in ['model_dir', 'log_dir', 'tensorboard_dir']:
            if path_key in self.config['paths']:
                os.makedirs(self.config['paths'][path_key], exist_ok=True)
    
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        valence_preds, valence_targets = [], []
        activation_preds, activation_targets = [], []
        
        for batch_idx, batch in enumerate(train_loader):
            # Move to device
            features = batch['features'].to(self.device)
            lengths = batch['lengths'].to(self.device)
            valence_true = batch['valence'].to(self.device)
            activation_true = batch['activation'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            valence_pred, activation_pred, _ = self.model(features, lengths)
            
            # Calculate losses
            valence_loss = self.criterion(valence_pred.squeeze(), valence_true)
            activation_loss = self.criterion(activation_pred.squeeze(), activation_true) 
            total_loss_batch = valence_loss + activation_loss 
            # Backward pass 
            total_loss_batch.backward() 
            # Gradient clipping 
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0) 
            self.optimizer.step() 
            # Accumulate metrics
            total_loss += total_loss_batch.item() 
            # Convert predictions to binary 
            valence_preds.extend((valence_pred.squeeze() > 0.5).cpu().numpy()) 
            activation_preds.extend((activation_pred.squeeze() > 0.5).cpu().numpy()) 
            valence_targets.extend(valence_true.cpu().numpy()) 
            activation_targets.extend(activation_true.cpu().numpy())
            
            # Log batch progress
            if batch_idx % 50 == 0:
                print(f'Batch {batch_idx}/{len(train_loader)}, Loss: {total_loss_batch.item():.4f}')
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(train_loader)
        valence_acc = accuracy_score(valence_targets, valence_preds)
        activation_acc = accuracy_score(activation_targets, activation_preds)
        
        return avg_loss, valence_acc, activation_acc
    
    def validate_epoch(self, val_loader):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0.0
        valence_preds, valence_targets = [], []
        activation_preds, activation_targets = [], []
        
        with torch.no_grad():
            for batch in val_loader:
                # Move to device
                features = batch['features'].to(self.device)
                lengths = batch['lengths'].to(self.device)
                valence_true = batch['valence'].to(self.device)
                activation_true = batch['activation'].to(self.device)
                
                # Forward pass
                valence_pred, activation_pred, _ = self.model(features, lengths)
                
                # Calculate losses
                valence_loss = self.criterion(valence_pred.squeeze(), valence_true) 
                activation_loss = self.criterion(activation_pred.squeeze(), activation_true) 
                total_loss_batch = valence_loss + activation_loss 
                # Accumulate metrics 
                total_loss += total_loss_batch.item() 
                # Convert predictions to binary 
                valence_preds.extend((valence_pred.squeeze() > 0.5).cpu().numpy()) 
                activation_preds.extend((activation_pred.squeeze() > 0.5).cpu().numpy()) 
                valence_targets.extend(valence_true.cpu().numpy()) 
                activation_targets.extend(activation_true.cpu().numpy())
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(val_loader)
        valence_acc = accuracy_score(valence_targets, valence_preds)
        activation_acc = accuracy_score(activation_targets, activation_preds)
        
        metrics = {
            'loss': avg_loss,
            'valence_acc': valence_acc,
            'activation_acc': activation_acc,
            'valence_preds': valence_preds,
            'valence_targets': valence_targets,
            'activation_preds': activation_preds,
            'activation_targets': activation_targets
        }
        
        return metrics
    
    def train(self, train_loader, val_loader):
        """Main training loop"""
        print("Starting training...")
        start_time = time.time()
        
        for epoch in range(self.config['training']['epochs']):
            print(f"\nEpoch {epoch+1}/{self.config['training']['epochs']}")
            print("-" * 50)
            
            # Train
            train_loss, train_valence_acc, train_activation_acc = self.train_epoch(train_loader)
            
            # Validate
            val_metrics = self.validate_epoch(val_loader)
            
            # Update learning rate
            self.scheduler.step(val_metrics['loss'])
            
            # Log metrics
            self.log_metrics(epoch, train_loss, train_valence_acc, train_activation_acc, val_metrics)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_valence_acc'].append(train_valence_acc)
            self.history['train_activation_acc'].append(train_activation_acc)
            self.history['val_valence_acc'].append(val_metrics['valence_acc'])
            self.history['val_activation_acc'].append(val_metrics['activation_acc'])
            
            # Print epoch results
            print("\n" + "=" * 50)
            print(f"📘 Epoch ({epoch+1}) Results")
            print("-" * 50)
            print(f"🔹 Train | Loss: {train_loss:.4f}")
            print(f"         | Valence Acc:    {train_valence_acc:.4f}")
            print(f"         | Activation Acc: {train_activation_acc:.4f}")
            print("-" * 50)
            print(f"🔸 Val   | Loss: {val_metrics['loss']:.4f}")
            print(f"         | Valence Acc:    {val_metrics['valence_acc']:.4f}")
            print(f"         | Activation Acc: {val_metrics['activation_acc']:.4f}")
            print("=" * 50 + "\n")

            # Calculate and display emotion class accuracy
            emotion_correct = sum(
                1 for v_true, a_true, v_pred, a_pred in zip(
                    val_metrics['valence_targets'],
                    val_metrics['activation_targets'],
                    val_metrics['valence_preds'],
                    val_metrics['activation_preds']
                ) if v_true == v_pred and a_true == a_pred
            )
            emotion_acc = emotion_correct / len(val_metrics['valence_targets'])
            print(f"👾Val Emotion Class Acc (4-class): {emotion_acc:.4f} ⭐")
            print("=" * 50 + "\n")

            
            # Early stopping check
            overall_val_acc = (val_metrics['valence_acc'] + val_metrics['activation_acc']) / 2
            should_stop = self.early_stopping.step(overall_val_acc, self.model)
            if should_stop:
                print(f"\n🛑 Early stopping triggered after epoch {epoch+1}")
                break
            
            # Save checkpoint
            if (epoch+1) % 5 == 0 or epoch == self.config['training']['epochs'] - 1:
                checkpoint_path = os.path.join(
                    self.config['paths']['model_dir'], 
                    f'checkpoint_epoch_{epoch+1}.pth'
                )
                save_checkpoint(self.model, self.optimizer, epoch, val_metrics['loss'], checkpoint_path)
        
        # Load best model
        if self.early_stopping.best_model_state is not None:
            self.model.load_state_dict(self.early_stopping.best_model_state)
            print("\n✨ Restored best model weights.")
        
        # Save final model
        final_model_path = os.path.join(self.config['paths']['model_dir'], 'best_model.pth')
        torch.save(self.model.state_dict(), final_model_path)
        print(f"Best model saved to {final_model_path}")
        
        # Training completed
        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time/3600:.2f} hours")
        
        # Plot training history
        self.plot_training_history()
        
        # Generate validation report
        final_val_metrics = self.validate_epoch(val_loader)
        self.generate_validation_report(final_val_metrics)
    
    def log_metrics(self, epoch, train_loss, train_valence_acc, train_activation_acc, val_metrics):
        """Log metrics to tensorboard"""
        self.writer.add_scalar('Loss/Train', train_loss, epoch)
        self.writer.add_scalar('Loss/Validation', val_metrics['loss'], epoch)
        
        self.writer.add_scalar('Accuracy/Train_Valence', train_valence_acc, epoch)
        self.writer.add_scalar('Accuracy/Train_Activation', train_activation_acc, epoch)
        self.writer.add_scalar('Accuracy/Val_Valence', val_metrics['valence_acc'], epoch)
        self.writer.add_scalar('Accuracy/Val_Activation', val_metrics['activation_acc'], epoch)
        
        self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
    
    def plot_training_history(self):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss plot
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Valence accuracy plot
        axes[0, 1].plot(self.history['train_valence_acc'], label='Train Valence Acc')
        axes[0, 1].plot(self.history['val_valence_acc'], label='Validation Valence Acc')
        axes[0, 1].set_title('Valence Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Activation accuracy plot
        axes[1, 0].plot(self.history['train_activation_acc'], label='Train Activation Acc')
        axes[1, 0].plot(self.history['val_activation_acc'], label='Validation Activation Acc')
        axes[1, 0].set_title('Activation Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Combined accuracy plot
        train_overall = [(v + a) / 2 for v, a in zip(self.history['train_valence_acc'], self.history['train_activation_acc'])]
        val_overall = [(v + a) / 2 for v, a in zip(self.history['val_valence_acc'], self.history['val_activation_acc'])]
        
        axes[1, 1].plot(train_overall, label='Train Overall Acc')
        axes[1, 1].plot(val_overall, label='Validation Overall Acc')
        axes[1, 1].set_title('Overall Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plot_path = os.path.join(self.config['paths']['log_dir'], 'training_history.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Training history plot saved to {plot_path}")
    
    def generate_validation_report(self, val_metrics):
        """Generate simplified validation report (accuracy-only)"""

        # Overall report
        report = {
            'overall_metrics': {
                'valence_accuracy': float(val_metrics['valence_acc']),
                'activation_accuracy': float(val_metrics['activation_acc']),
                'overall_accuracy': float((val_metrics['valence_acc'] + val_metrics['activation_acc']) / 2),
            }
        }

        # Save report
        report_path = os.path.join(self.config['paths']['log_dir'], 'validation_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        # Print report
        print(f"\n{'='*60}")
        print("VALIDATION REPORT")
        print(f"{'='*60}")

        print(f"\n📊 Overall Metrics:")
        print(f"  Overall Accuracy (avg): {report['overall_metrics']['overall_accuracy']:.4f}")

        print(f"\n💭 Valence Dimension:")
        print(f"  Accuracy:  {report['overall_metrics']['valence_accuracy']:.4f}")

        print(f"\n⚡ Activation Dimension:")
        print(f"  Accuracy:  {report['overall_metrics']['activation_accuracy']:.4f}")

        print(f"\n{'='*60}")
        print(f"Report saved to: {report_path}")
        print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Train Speech Emotion Recognition Model')
    parser.add_argument('--config', type=str, default='config.json', help='Path to config file')
    parser.add_argument('--train_data', type=str, default='./dataset/train.json', help='Path to training data')
    parser.add_argument('--val_data', type=str, default='./dataset/val.json', help='Path to validation data')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    print("Loading and preparing data...")
    
    # Check if separate train/val files are provided
    if args.val_data and args.train_data:
        print("Using pre-split train and validation data")
        from dataset import SpeechEmotionDataset
        
        # Load datasets directly
        train_dataset = SpeechEmotionDataset(data_path=args.train_data)
        val_dataset = SpeechEmotionDataset(data_path=args.val_data)

    # Create data loaders
    train_loader, val_loader = create_dataloaders(
        train_dataset, 
        val_dataset,
        batch_size_train=config['training']['batch_size'],
        batch_size_val=config['training']['val_batch_size'],
        num_workers=config['training']['num_workers']
    )
    
    # Create trainer and start training
    trainer = SERTrainer(config)
    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()