import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.encoder import Encoder
from utils.dataset import UnlabeledImageDataset

from pathlib import Path

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASET_DIR = Path("E:/Dataset/Extraksi Feature/resized_256x256")
# DATASET_DIR = Path("G:/Shared drives/Nusaheritage.id/Dataset Patung/resized_256x256")


class DataPrefetcher:
    """
    Prefetcher untuk memuat data ke GPU secara asynchronous.
    Menggunakan CUDA streams untuk overlap data transfer dengan computation.
    Ini menghindari deadlock di memory dengan memuat batch berikutnya
    sementara GPU sedang memproses batch saat ini.
    """
    def __init__(self, loader):
        self.loader = iter(loader)
        self.stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self.next_view1 = None
        self.next_view2 = None
        self.preload()
    
    def preload(self):
        """Preload batch berikutnya ke pinned memory, lalu transfer ke GPU."""
        try:
            self.next_view1, self.next_view2 = next(self.loader)
        except StopIteration:
            self.next_view1 = None
            self.next_view2 = None
            return
        
        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                self.next_view1 = self.next_view1.to(device, non_blocking=True)
                self.next_view2 = self.next_view2.to(device, non_blocking=True)
        else:
            self.next_view1 = self.next_view1.to(device)
            self.next_view2 = self.next_view2.to(device)
    
    def next(self):
        """Ambil batch yang sudah di-prefetch dan mulai prefetch batch berikutnya."""
        if self.stream is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
        
        view1 = self.next_view1
        view2 = self.next_view2
        
        if view1 is not None:
            view1.record_stream(torch.cuda.current_stream()) if self.stream else None
            view2.record_stream(torch.cuda.current_stream()) if self.stream else None
        
        self.preload()
        return view1, view2
    
    def __iter__(self):
        return self
    
    def __next__(self):
        view1, view2 = self.next()
        if view1 is None:
            raise StopIteration
        return view1, view2


class ProjectionHead(nn.Module):
    """MLP projection head for contrastive learning."""
    def __init__(self, in_dim=512, hidden_dim=512, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)


def nt_xent_loss(z1, z2, temperature=0.5):
    """
    NT-Xent Loss (Normalized Temperature-scaled Cross Entropy Loss)
    Used in SimCLR for contrastive learning.
    
    Args:
        z1: First view embeddings [batch_size, dim]
        z2: Second view embeddings [batch_size, dim]
        temperature: Temperature parameter for scaling
    
    Returns:
        Contrastive loss value
    """
    batch_size = z1.shape[0]
    
    # Normalize embeddings
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    
    # Concatenate both views: [2*batch_size, dim]
    z = torch.cat([z1, z2], dim=0)
    
    # Compute similarity matrix: [2*batch_size, 2*batch_size]
    sim_matrix = torch.mm(z, z.t()) / temperature
    
    # Create mask to exclude self-similarity (diagonal)
    mask = torch.eye(2 * batch_size, device=device).bool()
    sim_matrix = sim_matrix.masked_fill(mask, -float('inf'))
    
    # For each sample in z1, the positive is the corresponding sample in z2
    # Labels: for sample i in z1, positive is at index i + batch_size
    # For sample i in z2, positive is at index i
    labels = torch.cat([
        torch.arange(batch_size, 2 * batch_size),  # z1's positives are in z2
        torch.arange(batch_size)                    # z2's positives are in z1
    ], dim=0).to(device)
    
    # Cross entropy loss
    loss = F.cross_entropy(sim_matrix, labels)
    
    return loss


def train():
    print(f"Using device: {device}")
    print(f"Loading dataset from: {DATASET_DIR}")
    
    # Create dataset with contrastive augmentation
    dataset = UnlabeledImageDataset(DATASET_DIR, contrastive=True)
    
    # DataLoader dengan pin_memory=True untuk transfer cepat ke GPU
    # num_workers=4 untuk parallel data loading di CPU
    # persistent_workers=True untuk menghindari overhead re-spawning workers
    loader = DataLoader(
        dataset, 
        batch_size=32, 
        shuffle=True, 
        num_workers=4,  # Gunakan multiple workers untuk parallel loading
        pin_memory=True,  # Pin memory untuk transfer cepat ke GPU
        persistent_workers=True,  # Workers tetap hidup antar epoch
        prefetch_factor=2  # Prefetch 2 batch per worker
    )
    
    print(f"Dataset size: {len(dataset)} images")
    
    # Initialize models
    encoder = Encoder().to(device)
    projector = ProjectionHead().to(device)
    
    # Optimizer
    optimizer = optim.Adam(
        list(encoder.parameters()) + list(projector.parameters()),
        lr=1e-3,
        weight_decay=1e-6
    )
    
    # Training loop
    encoder.train()
    projector.train()
    
    num_epochs = 500
    
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        
        # Gunakan DataPrefetcher untuk async data transfer ke GPU
        # Data akan di-prefetch ke memory terlebih dahulu, lalu ditransfer ke GPU
        # secara non-blocking menggunakan CUDA streams
        prefetcher = DataPrefetcher(loader)
        
        for view1, view2 in prefetcher:
            # Data sudah di GPU (dipindahkan oleh prefetcher secara non-blocking)
            # Forward pass through encoder and projection head
            z1 = projector(encoder(view1))
            z2 = projector(encoder(view2))
            
            # Compute contrastive loss
            loss = nt_xent_loss(z1, z2)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
    
    # Save the trained encoder
    torch.save(encoder.state_dict(), "encoder.pth")
    print("Encoder saved to encoder.pth")


if __name__ == "__main__":
    train()
