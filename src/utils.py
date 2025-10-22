import os
import random
import numpy as np
import torch
import json
from datetime import datetime
import copy


def set_seed(seed=42):
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed}")


def save_checkpoint(model, optimizer, epoch, loss, filepath, **kwargs):
    """
    Save model checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss
        filepath: Path to save checkpoint
        **kwargs: Additional data to save
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'timestamp': datetime.now().isoformat(),
        **kwargs
    }
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(filepath, model=None, optimizer=None, map_location=None):
    """
    Load model checkpoint
    
    Args:
        filepath: Path to checkpoint file
        model: PyTorch model (optional)
        optimizer: Optimizer (optional)
        map_location: Device mapping for loading
    
    Returns:
        checkpoint: Loaded checkpoint data
    """
    checkpoint = torch.load(filepath, map_location=map_location)
    
    if model is not None:
        model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded from {filepath}")
    print(f"Epoch: {checkpoint['epoch']}, Loss: {checkpoint['loss']:.4f}")
    
    return checkpoint


class EarlyStopping:
    """
    Early stopping utility to stop training when validation metric stops improving
    """
    def __init__(self, patience=10, min_delta=0.0001, restore_best_weights=True, mode='max'):
        """
        Initialize early stopping
        
        Args:
            patience: Number of epochs to wait without improvement
            min_delta: Minimum change to qualify as improvement
            restore_best_weights: Whether to restore best model weights
            mode: 'max' for metrics to maximize (accuracy), 'min' for metrics to minimize (loss)
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.mode = mode
        
        self.wait = 0
        self.best_metric = None
        self.best_model_state = None
        self.stopped_epoch = 0
        
        if mode == 'max':
            self.monitor_op = np.greater
            self.min_delta *= 1
        else:
            self.monitor_op = np.less
            self.min_delta *= -1
    
    def step(self, metric, model=None):
        """
        Check if early stopping should be triggered
        
        Args:
            metric: Current metric value
            model: PyTorch model (for saving best weights)
        
        Returns:
            bool: True if training should stop, False otherwise
        """
        if self.best_metric is None:
            self.best_metric = metric
            if model is not None and self.restore_best_weights:
                self.best_model_state = copy.deepcopy(model.state_dict())
        
        elif self.monitor_op(metric, self.best_metric + self.min_delta):
            self.best_metric = metric
            self.wait = 0
            if model is not None and self.restore_best_weights:
                self.best_model_state = copy.deepcopy(model.state_dict())
        else:
            self.wait += 1
        
        if self.wait >= self.patience:
            self.stopped_epoch = self.wait
            return True
        
        return False


class MetricTracker:
    """
    Utility to track and compute running averages of metrics
    """
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.metrics = {}
        self.counts = {}
    
    def update(self, **kwargs):
        """
        Update metrics
        
        Args:
            **kwargs: Metric name-value pairs
        """
        for name, value in kwargs.items():
            if name not in self.metrics:
                self.metrics[name] = 0.0
                self.counts[name] = 0
            
            self.metrics[name] += value
            self.counts[name] += 1
    
    def avg(self, name):
        """Get average value of a metric"""
        if name not in self.metrics:
            return 0.0
        return self.metrics[name] / self.counts[name]
    
    def get_all_avg(self):
        """Get all average metrics"""
        return {name: self.avg(name) for name in self.metrics.keys()}


class ConfigManager:
    """
    Configuration management utility
    """
    @staticmethod
    def load_config(config_path):
        """Load configuration from JSON file"""
        with open(config_path, 'r') as f:
            config = json.load(f)
        return config
    
    @staticmethod
    def save_config(config, config_path):
        """Save configuration to JSON file"""
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    @staticmethod
    def get_default_config():
        """Get default configuration"""
        return {
            "model": {
                "model_type": "simplified",
                "input_dim": 26,
                "hidden_dim": 256,
                "dropout": 0.3
            },
            "training": {
                "batch_size": 32,
                "epochs": 100,
                "learning_rate": 0.001,
                "weight_decay": 1e-5,
                "scheduler_step_size": 30,
                "scheduler_gamma": 0.1,
                "early_stopping_patience": 15,
                "min_delta": 0.001,
                "random_seed": 42,
                "num_workers": 4
            },
            "data": {
                "train_path": "data/train.json",
                "val_split": 0.2,
                "normalize": True
            },
            "paths": {
                "model_dir": "models",
                "log_dir": "logs",
                "tensorboard_dir": "runs"
            }
        }


def count_parameters(model):
    """
    Count the number of trainable parameters in a model
    
    Args:
        model: PyTorch model
    
    Returns:
        total_params: Total number of parameters
        trainable_params: Number of trainable parameters
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total_params, trainable_params


def format_time(seconds):
    """
    Format time in seconds to human-readable format
    
    Args:
        seconds: Time in seconds
    
    Returns:
        formatted_time: Human-readable time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        return f"{seconds//60:.0f}m {seconds%60:.0f}s"
    else:
        return f"{seconds//3600:.0f}h {(seconds%3600)//60:.0f}m {seconds%60:.0f}s"


def create_run_name(config):
    """
    Create a unique run name based on configuration
    
    Args:
        config: Configuration dictionary
    
    Returns:
        run_name: Unique run name
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config['model']['model_type']
    hidden_dim = config['model']['hidden_dim']
    lr = config['training']['learning_rate']
    batch_size = config['training']['batch_size']
    
    run_name = f"{model_type}_h{hidden_dim}_lr{lr}_bs{batch_size}_{timestamp}"
    return run_name


def setup_logging_dirs(config, run_name=None):
    """
    Setup logging directories based on configuration
    
    Args:
        config: Configuration dictionary
        run_name: Optional run name for subdirectories
    
    Returns:
        updated_config: Configuration with updated paths
    """
    if run_name is None:
        run_name = create_run_name(config)
    
    # Update paths with run name
    base_model_dir = config['paths']['model_dir']
    base_log_dir = config['paths']['log_dir']
    base_tensorboard_dir = config['paths']['tensorboard_dir']
    
    config['paths']['model_dir'] = os.path.join(base_model_dir, run_name)
    config['paths']['log_dir'] = os.path.join(base_log_dir, run_name)
    config['paths']['tensorboard_dir'] = os.path.join(base_tensorboard_dir, run_name)
    
    # Create directories
    for path in [config['paths']['model_dir'], config['paths']['log_dir'], config['paths']['tensorboard_dir']]:
        os.makedirs(path, exist_ok=True)
    
    print(f"Logging setup for run: {run_name}")
    return config


def print_model_summary(model, input_size=(1, 15, 26)):
    """
    Print model summary
    
    Args:
        model: PyTorch model
        input_size: Input tensor size for testing
    """
    total_params, trainable_params = count_parameters(model)
    
    print(f"\nModel Summary:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    device = next(model.parameters()).device
    dummy_input = torch.randn(input_size).to(device)
    dummy_lengths = torch.tensor([input_size[1]]).to(device)
    
    model.eval()
    with torch.no_grad():
        try:
            valence_pred, activation_pred, attention_weights = model(dummy_input, dummy_lengths)
            print(f"Input shape: {dummy_input.shape}")
            print(f"Output shapes: Valence {valence_pred.shape}, Activation {activation_pred.shape}")
            print(f"Attention weights shape: {attention_weights.shape}")
        except Exception as e:
            print(f"Forward pass test failed: {e}")


def validate_config(config):
    """
    Validate configuration parameters
    
    Args:
        config: Configuration dictionary
    
    Returns:
        bool: True if config is valid, False otherwise
    """
    required_sections = ['model', 'training', 'data', 'paths']
    
    for section in required_sections:
        if section not in config:
            print(f"Missing required config section: {section}")
            return False
    
    # Validate specific parameters
    if config['model']['input_dim'] <= 0:
        print("Input dimension must be positive")
        return False
    
    if config['training']['batch_size'] <= 0:
        print("Batch size must be positive")
        return False
    
    if config['training']['learning_rate'] <= 0:
        print("Learning rate must be positive")
        return False
    
    if not 0 < config['data']['val_split'] < 1:
        print("Validation split must be between 0 and 1")
        return False
    
    return True


def merge_configs(base_config, override_config):
    """
    Merge two configuration dictionaries
    
    Args:
        base_config: Base configuration
        override_config: Configuration to override base
    
    Returns:
        merged_config: Merged configuration
    """
    merged = copy.deepcopy(base_config)
    
    for key, value in override_config.items():
        if isinstance(value, dict) and key in merged:
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged


if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")
    
    # Test config manager
    default_config = ConfigManager.get_default_config()
    print("Default config created")
    
    # Test early stopping
    early_stopping = EarlyStopping(patience=3, mode='max')
    print("Early stopping initialized")
    
    # Test metric tracker
    tracker = MetricTracker()
    tracker.update(loss=0.5, accuracy=0.8)
    tracker.update(loss=0.4, accuracy=0.85)
    print(f"Average metrics: {tracker.get_all_avg()}")
    
    # Test time formatting
    print(f"Time formatting: {format_time(3665)}")
    
    # Test run name creation
    run_name = create_run_name(default_config)
    print(f"Run name: {run_name}")
    
    print("All utilities working correctly!")