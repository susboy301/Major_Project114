"""
CNN Block Analyzer for RDHEI Enhancement
Provides:
1. Block complexity classification (smooth/edge/complex)
2. Zero bit-plane prediction (0-8)
"""
import torch
import torch.nn as nn
import numpy as np
import os

class ComplexityClassifier(nn.Module):
    """
    Classifies image blocks into 3 categories:
    0: Smooth (low variance)
    1: Edge (medium variance)
    2: Complex (high variance)
    """
    def __init__(self, block_size=8):
        super(ComplexityClassifier, self).__init__()
        self.block_size = block_size
        
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Global pooling
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(32, 3)  # 3 classes
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class BitPlanePredictor(nn.Module):
    """
    Predicts number of consecutive zero-valued high bit-planes (0-8)
    """
    def __init__(self, block_size=8):
        super(BitPlanePredictor, self).__init__()
        self.block_size = block_size
        
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 3
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Global pooling
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.regressor = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, 9),  # Output 9 values (0-8)
            nn.Softmax(dim=1)  # Probability distribution
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.regressor(x)
        return x

class CNNBlockAnalyzer:
    """
    Unified CNN analyzer for block-level image analysis
    """
    def __init__(self, block_size=8, device='cuda'):
        self.block_size = block_size
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Initialize models
        self.complexity_net = ComplexityClassifier(block_size).to(self.device)
        self.bitplane_net = BitPlanePredictor(block_size).to(self.device)
        
        self.complexity_net.eval()
        self.bitplane_net.eval()
        
        self.models_loaded = False
    
    def load_models(self, complexity_path=None, bitplane_path=None):
        """Load pretrained model weights"""
        if complexity_path is None:
            complexity_path = os.path.join('cnn_module', 'models', 'complexity_net_bows2.pth')
        if bitplane_path is None:
            bitplane_path = os.path.join('cnn_module', 'models', 'bitplane_net_bows2.pth')
        
        try:
            self.complexity_net.load_state_dict(
                torch.load(complexity_path, map_location=self.device)
            )
            self.bitplane_net.load_state_dict(
                torch.load(bitplane_path, map_location=self.device)
            )
            self.models_loaded = True
            print(f"✓ CNN Block Analyzer loaded on {self.device}")
            return True
        except Exception as e:
            print(f"⚠ Failed to load CNN models: {e}")
            return False
    
    def analyze_single_block(self, block):
        """
        Analyze a single block
        Args:
            block: numpy array of shape (block_size, block_size)
        Returns:
            complexity_class: int (0=smooth, 1=edge, 2=complex)
            zero_planes: int (0-8, number of zero high bit-planes)
            confidence_scores: dict with detailed predictions
        """
        if not self.models_loaded:
            # Fallback to simple heuristic
            var = np.var(block)
            if var < 100:
                complexity_class = 0
            elif var < 400:
                complexity_class = 1
            else:
                complexity_class = 2
            
            # Count actual zero planes
            zero_planes = self._count_zero_planes(block)
            
            return complexity_class, zero_planes, {'fallback': True}
        
        # Prepare input
        block_t = torch.FloatTensor(block).unsqueeze(0).unsqueeze(0).to(self.device) / 255.0
        
        with torch.no_grad():
            # Complexity classification
            complexity_logits = self.complexity_net(block_t)
            complexity_probs = torch.softmax(complexity_logits, dim=1)
            complexity_class = complexity_logits.argmax(1).item()
            
            # Bit-plane prediction
            bitplane_probs = self.bitplane_net(block_t)
            zero_planes = bitplane_probs.argmax(1).item()
            
            confidence_scores = {
                'complexity_probs': complexity_probs.cpu().numpy()[0],
                'bitplane_probs': bitplane_probs.cpu().numpy()[0],
                'complexity_confidence': complexity_probs.max().item(),
                'bitplane_confidence': bitplane_probs.max().item()
            }
        
        return complexity_class, zero_planes, confidence_scores
    
    def analyze_image(self, image):
        """
        Analyze entire image block-by-block
        Args:
            image: numpy array of shape (H, W)
        Returns:
            complexity_map: 2D array of complexity classes
            bitplane_map: 2D array of predicted zero planes
            statistics: dict with aggregate statistics
        """
        h, w = image.shape
        bh = h // self.block_size
        bw = w // self.block_size
        
        complexity_map = np.zeros((bh, bw), dtype=np.uint8)
        bitplane_map = np.zeros((bh, bw), dtype=np.uint8)
        
        complexity_counts = {0: 0, 1: 0, 2: 0}
        bitplane_counts = {i: 0 for i in range(9)}
        
        for i in range(bh):
            for j in range(bw):
                block = image[i*self.block_size:(i+1)*self.block_size,
                            j*self.block_size:(j+1)*self.block_size]
                
                comp, bp, _ = self.analyze_single_block(block)
                
                complexity_map[i, j] = comp
                bitplane_map[i, j] = bp
                
                complexity_counts[comp] += 1
                bitplane_counts[bp] += 1
        
        total_blocks = bh * bw
        statistics = {
            'total_blocks': total_blocks,
            'complexity_distribution': {
                'smooth': complexity_counts[0] / total_blocks,
                'edge': complexity_counts[1] / total_blocks,
                'complex': complexity_counts[2] / total_blocks
            },
            'average_zero_planes': sum(bp * count for bp, count in bitplane_counts.items()) / total_blocks,
            'bitplane_histogram': bitplane_counts
        }
        
        return complexity_map, bitplane_map, statistics
    
    def _count_zero_planes(self, block):
        """Count actual consecutive zero bit-planes"""
        zero_count = 0
        for plane in range(8):
            plane_vals = (block >> (7 - plane)) & 1
            if np.all(plane_vals == 0):
                zero_count += 1
            else:
                break
        return zero_count
    
    def get_embedding_hints(self, complexity_map, bitplane_map):
        """
        Convert CNN predictions to embedding optimization hints
        Returns: dict with optimization parameters
        """
        hints = {
            'complexity_map': complexity_map,
            'bitplane_map': bitplane_map,
            'block_priorities': self._compute_block_priorities(complexity_map, bitplane_map)
        }
        return hints
    
    def _compute_block_priorities(self, complexity_map, bitplane_map):
        """
        Compute embedding priority for each block
        Higher priority = better for embedding
        """
        # Smooth blocks with many zero planes = high priority
        priority = bitplane_map.astype(float)
        priority[complexity_map == 0] *= 1.5  # Boost smooth blocks
        priority[complexity_map == 2] *= 0.7  # Penalize complex blocks
        return priority
