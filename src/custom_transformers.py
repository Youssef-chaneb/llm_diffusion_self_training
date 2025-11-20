import os               # For file and path operations (check_file_exists, extract_dataset)
from sre_parse import Tokenizer
import urllib.request   # For downloading dataset files from URLs
import tarfile          # For extracting .tar.gz dataset archives
import test
import torch            # Main PyTorch library for tensor operations and deep learning
import torch.nn as nn   # Neural network modules, layers, and utilities
import torch.nn.functional as F  # For softmax
from torch.utils.data import DataLoader, IterableDataset  # For efficient data loading
from tqdm import tqdm   # For progress bars
import re               # For preprocessing text (replacing num


def initialize_weights(model):
    """
    Fixed initialization function. 
    Uses Normal(0, 0.02) which is safer for Transformers than Xavier.
    Corrects the 'model vs module' typo and ensures in-place modification.
    """
    print("Applying safe initialization...")
    
    for module in model.modules():
          # FIX: changed 'model' to 'module' here so it works
          if isinstance(module, nn.Linear):
              # Xavier uniform initialization for linear layers
              nn.init.xavier_uniform_(module.weight)
              if module.bias is not None:
                  nn.init.zeros_(module.bias)
          
          elif isinstance(module, nn.Embedding):
              # Initialize embedding layers with normal distribution
              nn.init.normal_(module.weight, mean=0, std=0.02)
              if hasattr(module, 'padding_idx') and module.padding_idx is not None:
                  with torch.no_grad():
                      module.weight[module.padding_idx].fill_(0)
                      
          # Custom Module Handling (Using Xavier as requested)
          elif isinstance(module, AttentionHead):
              nn.init.xavier_uniform_(module.W_Q)
              nn.init.xavier_uniform_(module.W_K)
              nn.init.xavier_uniform_(module.W_V)
              
          elif isinstance(module, MultiHeadAttention):
              nn.init.xavier_uniform_(module.W_O)
              
          elif isinstance(module, DecoderLanguageModel):
              # Check if output exists and is a parameter
              if hasattr(module, 'output') and isinstance(module.output, nn.Parameter):
                  nn.init.xavier_uniform_(module.output)
                  
          elif isinstance(module, RMSNorm):
              nn.init.ones_(module.scale)
              
          elif isinstance(module, MLP):
              nn.init.xavier_uniform_(module.W_1)
              nn.init.xavier_uniform_(module.W_2)
              if hasattr(module, 'B_1'): nn.init.zeros_(module.B_1)
              if hasattr(module, 'B_2'): nn.init.zeros_(module.B_2)



def rope(x, theta_base=10000.0):
    """
    Implements Rotary Position Embedding (RoPE) for transformer attention.
    RoPE encodes position information through rotation matrices applied to pairs of dimensions.

    Args:
        x: Input tensor of shape (batch_size, seq_len, emb_dim)
        theta_base: Base for computing rotation frequencies (default: 10000.0)

    Returns:
        Tensor with position information encoded through rotations
    """
    batch_size, seq_len, emb_dim = x.size()
    assert emb_dim % 2 == 0, "Embedding dimensionality must be even for RoPE"

    # Generate sequence position indices
    pos = torch.arange(0, seq_len, dtype=torch.float32, device=x.device)
    pos = pos.unsqueeze(0).expand(batch_size, seq_len)

    # Compute frequency bands for each dimension pair
    # Modified: frequencies start from p=1 and use (p-1) in exponent
    p = torch.arange(1, emb_dim // 2 + 1, dtype=torch.float32, device=x.device)
    theta_p = 1.0 / (theta_base ** (2 * (p - 1) / emb_dim))

    # Compute rotation angles for each position and frequency
    pos = pos.unsqueeze(-1)
    theta = pos * theta_p

    # Compute rotation components
    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)

    # Split input into alternating dimensions
    x1 = x[..., 0::2]  # Dimensions at indices 0,2,4,...
    x2 = x[..., 1::2]  # Dimensions at indices 1,3,5,...

    # Apply 2D rotations to each pair
    x_rotated_1 = x1 * cos_theta - x2 * sin_theta
    x_rotated_2 = x1 * sin_theta + x2 * cos_theta

    # Recombine rotated pairs into final output
    x_rotated = torch.stack((x_rotated_1, x_rotated_2), dim=-1).reshape(batch_size, seq_len, emb_dim)

    return x_rotated

# def rope( x):
#     theta = 10000
#     _, seq_len, d = x.shape
#     x_pairs = x.view(*x.shape[:-1], -1, 2)
#     even = x_pairs[...,:, 0]
#     odd = x_pairs[...,:, 1]
#     p = torch.arange(d//2, device=x.device, dtype=x.dtype)
#     pos = torch.arange(seq_len, device=x.device).unsqueeze(1)
#     freq = 1.0/theta**(2*p/d)
#     sin = torch.sin(freq*pos).unsqueeze(0)
#     cos = torch.cos(freq*pos).unsqueeze(0)
#     rot_x1= even*cos - odd*sin
#     rot_x2 = even*sin + odd*cos

#     x_rot = torch.stack((rot_x1, rot_x2), dim=-1)
#     return x_rot.view_as(x)


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization
    A simplified alternative to Layer Normalization that only uses RMS statistics
    """
    def __init__(self, emb_dim, epsilon=1e-8):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(emb_dim))  # Learnable scale parameter
        self.epsilon = epsilon  # Learnable scale parameter

    def forward(self, x):
        squared_x = x**2
        mean_squared = torch.mean(squared_x, dim=-1,keepdim=True)
        rms = torch.sqrt(mean_squared + self.epsilon)


        #Normalize and scale
        x_normalized = x/rms
        output = x_normalized*self.scale

        return output

    



class AttentionHead(nn.Module):
    def __init__(self, emb_dim, d_h):
        super().__init__()
        self.W_Q = nn.Parameter(torch.empty(emb_dim, d_h))
        self.W_K= nn.Parameter(torch.empty(emb_dim, d_h))
        self.W_V= nn.Parameter(torch.empty(emb_dim, d_h))
        self.d_h = d_h

    def forward(self, x,mask):
        Q = x @ self.W_Q
        K = x @ self.W_K
        V = x @ self.W_V

        Q, K = rope(Q), rope(K)
        scores = Q @ K.transpose(-2, -1) / (self.d_h**0.5)
        masked_scores = scores.masked_fill(mask == 0, -float('inf'))
        attention_weights = torch.softmax(masked_scores, dim=-1)
        return attention_weights @ V

class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, num_heads):
        super().__init__()
        d_h = emb_dim // num_heads 
        self.heads = nn.ModuleList([AttentionHead(emb_dim,d_h) for _ in range(num_heads)])
        self.W_O = nn.Parameter(torch.empty(emb_dim,emb_dim))

    def forward(self, x,mask):
        head_outputs = [head(x,mask) for head in self.heads]
        x = torch.cat(head_outputs, dim = -1)
        return x @ self.W_O

class MLP(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.W_1 = nn.Parameter(torch.empty(emb_dim, emb_dim*4))
        self.B_1 = nn.Parameter(torch.empty(emb_dim*4))
        self.W_2 = nn.Parameter(torch.empty(emb_dim*4,emb_dim))
        self.B_2 = nn.Parameter(torch.empty(emb_dim))
    
    def forward(self, x): 
        x = x @ self.W_1 + self.B_1
        x = torch.relu(x)
        x = x @ self.W_2 + self.B_2
        return x

class DecoderBlock(nn.Module):
    def __init__(self, emb_dim, num_heads):
        super().__init__()
        self.norm1 = RMSNorm(emb_dim)
        self.attn = MultiHeadAttention(emb_dim, num_heads)
        self.norm2 = RMSNorm(emb_dim)
        self.mlp = MLP(emb_dim)
    
    def forward(self, x, mask):
        attn_out = self.attn(self.norm1(x),mask)
        x = x +attn_out
        mlp_out = self.mlp(self.norm2(x))
        x = x + mlp_out
        return x

class DecoderLanguageModel(nn.Module):
    def __init__(
        self, vocab_size, emb_dim,
        num_heads, num_blocks, pad_idx
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, emb_dim,
            padding_idx = pad_idx
        )
        self.layers = nn.ModuleList([
            DecoderBlock(emb_dim,num_heads) for _ in range(num_blocks)
        ])
        self.output = nn.Parameter(torch.rand(emb_dim, vocab_size))

    def forward(self, x):
        x = self.embedding(x)
        _, seq_len, _ = x.shape
        mask = torch.tril(torch.ones(seq_len, seq_len, device = x.device))
        for layer in self.layers:
            x = layer(x,mask)
        return x @ self.output