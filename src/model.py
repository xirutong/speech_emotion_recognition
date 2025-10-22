import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """
    Attention mechanism to focus on important temporal frames
    """
    def __init__(self, hidden_dim):
        super(AttentionLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.attention = nn.Linear(hidden_dim, 1)
        
    def forward(self, encoder_outputs, mask=None):
        # encoder_outputs: (batch_size, seq_len, hidden_dim)
        # mask: (batch_size, seq_len)
        
        attention_scores = self.attention(encoder_outputs).squeeze(-1)
        
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(attention_scores, dim=1)
        context_vector = torch.sum(attention_weights.unsqueeze(-1) * encoder_outputs, dim=1)
        
        return context_vector, attention_weights


class SER2DCNNwithAttention(nn.Module):
    """
    2D CNN + Attention model for Speech Emotion Recognition
    
    Architecture treats input as 2D image:
    - Height: 26 (frequency bins / logMel features)
    - Width: T (time frames, variable)
    - Channels: 1 (single channel spectrogram)
    
    2D convolutions capture time-frequency patterns
    """
    
    def __init__(self, 
                 input_dim=26,
                 hidden_dim=256,
                 dropout=0.3):
        super(SER2DCNNwithAttention, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # 2D CNN layers for time-frequency pattern extraction
        # Input: (batch, 1, 26, time)
        
        # Block 1: Extract low-level time-frequency patterns
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=(3, 3),  # 3x3 time-frequency window
            stride=1,
            padding=(1, 1)
        )
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))  # Downsample
        
        # Block 2: Extract mid-level patterns
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=(3, 3),
            stride=1,
            padding=(1, 1)
        )
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))
        
        # Block 3: Extract high-level patterns
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=(3, 3),
            stride=1,
            padding=(1, 1)
        )
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # Only freq dimension
        
        # Block 4: Deep feature extraction
        self.conv4 = nn.Conv2d(
            in_channels=128,
            out_channels=256,
            kernel_size=(3, 3),
            stride=1,
            padding=(1, 1)
        )
        self.bn4 = nn.BatchNorm2d(256)
        
        self.dropout = nn.Dropout(dropout)
        
        # Calculate feature map size after convolutions
        # After 3 pooling layers: freq_dim = 26 -> 13 -> 6 -> 3
        self.freq_dim_after_conv = 3
        
        # Project 2D features to 1D temporal sequence
        self.feature_projection = nn.Linear(256 * self.freq_dim_after_conv, hidden_dim)
        
        # Attention mechanism over time
        self.attention = AttentionLayer(hidden_dim)
        
        # Classification heads
        self.valence_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.activation_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x, lengths=None):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, time_frames, freq_bins)
               where freq_bins = 26 (logMel features)
            lengths: Actual sequence lengths for each sample (batch_size,)
        
        Returns:
            valence_pred: Valence predictions (batch_size, 1)
            activation_pred: Activation predictions (batch_size, 1)
            attention_weights: Attention weights (batch_size, time_frames)
        """
        batch_size, time_frames, freq_bins = x.shape
        
        # Create padding mask if lengths are provided
        mask = None
        if lengths is not None:
            mask = torch.arange(time_frames, device=x.device).expand(
                batch_size, time_frames
            ) < lengths.unsqueeze(1)
        
        # Reshape to 2D CNN input: (batch, channels, height, width)
        # (batch, time, freq) -> (batch, 1, freq, time)
        x = x.transpose(1, 2)  # (batch, freq, time)
        x = x.unsqueeze(1)     # (batch, 1, freq, time)
        
        # Apply 2D CNN blocks
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.dropout(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = self.dropout(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool3(x)
        x = self.dropout(x)
        
        # Block 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # x shape: (batch, 256, freq_reduced, time_reduced)
        batch, channels, freq_reduced, time_reduced = x.shape
        
        # Reshape to temporal sequence: (batch, time_reduced, channels * freq_reduced)
        x = x.permute(0, 3, 1, 2)  # (batch, time_reduced, channels, freq_reduced)
        x = x.contiguous().view(batch, time_reduced, channels * freq_reduced)
        
        # Project to hidden dimension
        x = self.feature_projection(x)  # (batch, time_reduced, hidden_dim)
        
        # Adjust mask for reduced time dimension
        if mask is not None:
            # Calculate time reduction factor
            time_reduction = time_frames // time_reduced
            reduced_mask = mask[:, ::time_reduction][:, :time_reduced]
        else:
            reduced_mask = None
        
        # Apply attention
        context_vector, attention_weights = self.attention(x, reduced_mask)
        
        # Generate predictions
        valence_pred = self.valence_classifier(context_vector)
        activation_pred = self.activation_classifier(context_vector)
        
        return valence_pred, activation_pred, attention_weights

def create_2dcnn(**kwargs):
    """
    Factory function to create 2D CNN models
    
    Args:
        **kwargs: Model parameters
    
    Returns:
        model: 2D CNN model instance
    """
    return SER2DCNNwithAttention(**kwargs)



if __name__ == "__main__":
    # Test the 2D CNN model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = create_2dcnn(input_dim=26, hidden_dim=256).to(device)
    
    print("="*60)
    print("2D CNN MODEL ARCHITECTURE")
    print("="*60)
    print(model)
    print("="*60)
    
    # Test input
    batch_size = 4
    time_frames = 15
    freq_bins = 26
    
    x = torch.randn(batch_size, time_frames, freq_bins).to(device)
    lengths = torch.tensor([12, 15, 10, 8]).to(device)
    
    # Forward pass
    valence_pred, activation_pred, attention_weights = model(x, lengths)
    
    print(f"\nTest Forward Pass:")
    print(f"Input shape: {x.shape}")
    print(f"Valence predictions shape: {valence_pred.shape}")
    print(f"Activation predictions shape: {activation_pred.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Statistics:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: ~{total_params * 4 / 1024 / 1024:.2f} MB")
    
    print("\n✅ 2D CNN model test completed successfully!")