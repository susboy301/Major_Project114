"""
Training script for CNN Block Analyzer
Trains on BOSSBase and BOWS2 datasets
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from PIL import Image
import random

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cnn_module.block_analyser import ComplexityClassifier, BitPlanePredictor

# Dataset paths
BOSS_PATH = r"C:\Users\Mayoo\Downloads\Reversible_Data_Hiding\Reversible_Data_Hiding\datasets\BOSSbase_1.01"
BOWS_PATH = r"C:\Users\Mayoo\Downloads\Reversible_Data_Hiding\Reversible_Data_Hiding\datasets\BOWS2\cover"
SAVE_DIR = "cnn_module/models"

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BLOCK_SIZE = 8
BLOCKS_PER_IMAGE = 200
BATCH_SIZE = 256
EPOCHS = 20

def compute_ground_truth_labels(block):
    """
    Compute ground truth labels for training
    Returns:
        complexity_label: 0 (smooth), 1 (edge), 2 (complex)
        bitplane_label: 0-8 (number of zero high bit-planes)
    """
    # Complexity based on variance
    variance = np.var(block)
    if variance < 100:
        complexity = 0  # smooth
    elif variance < 400:
        complexity = 1  # edge
    else:
        complexity = 2  # complex
    
    # Count consecutive zero high bit-planes
    zero_planes = 0
    for plane in range(8):
        plane_vals = (block >> (7 - plane)) & 1
        if np.all(plane_vals == 0):
            zero_planes += 1
        else:
            break
    
    return complexity, zero_planes

class BlockDataset(Dataset):
    """Dataset of image blocks with labels"""
    def __init__(self, image_paths, block_size=8, blocks_per_image=200):
        self.paths = image_paths
        self.block_size = block_size
        self.blocks_per_image = blocks_per_image
        
        print(f"Dataset: {len(image_paths)} images, {blocks_per_image} blocks/image")
    
    def __len__(self):
        return len(self.paths) * self.blocks_per_image
    
    def __getitem__(self, idx):
        # Determine which image
        img_idx = idx // self.blocks_per_image
        
        # Load image
        img_path = self.paths[img_idx]
        try:
            img = np.array(Image.open(img_path).convert('L'), dtype=np.uint8)
        except:
            # Fallback to a default block if image fails to load
            block = np.zeros((self.block_size, self.block_size), dtype=np.uint8)
            return torch.FloatTensor(block).unsqueeze(0) / 255.0, 0, 0
        
        # Extract random block
        h, w = img.shape
        if h < self.block_size or w < self.block_size:
            block = np.zeros((self.block_size, self.block_size), dtype=np.uint8)
        else:
            i = random.randint(0, h - self.block_size)
            j = random.randint(0, w - self.block_size)
            block = img[i:i+self.block_size, j:j+self.block_size]
        
        # Compute labels
        complexity, zero_planes = compute_ground_truth_labels(block)
        
        # Convert to tensor
        block_t = torch.FloatTensor(block).unsqueeze(0) / 255.0
        
        return block_t, complexity, zero_planes

def train_complexity_net(train_loader, val_loader):
    """Train complexity classifier"""
    print("\n" + "="*60)
    print("Training Complexity Classifier")
    print("="*60)
    
    model = ComplexityClassifier(BLOCK_SIZE).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        # Train
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for blocks, comp_labels, _ in pbar:
            blocks = blocks.to(DEVICE)
            comp_labels = comp_labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(blocks)
            loss = criterion(outputs, comp_labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += comp_labels.size(0)
            correct += predicted.eq(comp_labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        train_acc = 100. * correct / total
        
        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for blocks, comp_labels, _ in val_loader:
                blocks = blocks.to(DEVICE)
                comp_labels = comp_labels.to(DEVICE)
                outputs = model(blocks)
                _, predicted = outputs.max(1)
                val_total += comp_labels.size(0)
                val_correct += predicted.eq(comp_labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        print(f"Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        scheduler.step()
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join(SAVE_DIR, 'complexity_net_all.pth')
            torch.save(model.state_dict(), save_path)
            print(f"✓ Saved best model (acc: {best_acc:.2f}%)")
    
    return best_acc

def train_bitplane_net(train_loader, val_loader):
    """Train bit-plane predictor"""
    print("\n" + "="*60)
    print("Training Bit-Plane Predictor")
    print("="*60)
    
    model = BitPlanePredictor(BLOCK_SIZE).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        # Train
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for blocks, _, bp_labels in pbar:
            blocks = blocks.to(DEVICE)
            bp_labels = bp_labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(blocks)
            loss = criterion(outputs, bp_labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += bp_labels.size(0)
            correct += predicted.eq(bp_labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        train_acc = 100. * correct / total
        
        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for blocks, _, bp_labels in val_loader:
                blocks = blocks.to(DEVICE)
                bp_labels = bp_labels.to(DEVICE)
                outputs = model(blocks)
                _, predicted = outputs.max(1)
                val_total += bp_labels.size(0)
                val_correct += predicted.eq(bp_labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        print(f"Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        scheduler.step()
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join(SAVE_DIR, 'bitplane_net_all.pth')
            torch.save(model.state_dict(), save_path)
            print(f"✓ Saved best model (acc: {best_acc:.2f}%)")
    
    return best_acc

def main():
    print("="*60)
    print("CNN Block Analyzer Training")
    print("="*60)
    print(f"Device: {DEVICE}")
    print(f"Block size: {BLOCK_SIZE}x{BLOCK_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}\n")
    
    # Create save directory
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # Load image paths
    print("Loading dataset paths...")
    boss_images = [os.path.join(BOSS_PATH, f) for f in os.listdir(BOSS_PATH)
                    if f.lower().endswith(('.pgm', '.png', '.bmp', '.tif'))]
    
    bows_images = []
    if os.path.exists(BOWS_PATH):
        bows_images = [os.path.join(BOWS_PATH, f) for f in os.listdir(BOWS_PATH)
                      if f.lower().endswith(('.pgm', '.png', '.bmp', '.tif'))]
    
    all_images = bows_images + boss_images
    random.shuffle(all_images)
    
    print(f"Total images: {len(all_images)}")
    print(f"  BOSSbase: {len(boss_images)}")
    print(f"  BOWS2: {len(bows_images)}")
    
    # Split dataset
    train_size = int(len(all_images) * 0.8)
    val_size = int(len(all_images) * 0.1)
    
    train_images = all_images[:train_size]
    val_images = all_images[train_size:train_size+val_size]
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_images)} images")
    print(f"  Val: {len(val_images)} images")
    
    # Create dataloaders
    train_dataset = BlockDataset(train_images, BLOCK_SIZE, BLOCKS_PER_IMAGE)
    val_dataset = BlockDataset(val_images, BLOCK_SIZE, BLOCKS_PER_IMAGE)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                             shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                           shuffle=False, num_workers=4, pin_memory=True)
    
    # Train models
    comp_acc = train_complexity_net(train_loader, val_loader)
    bp_acc = train_bitplane_net(train_loader, val_loader)
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Complexity Classifier - Best Val Acc: {comp_acc:.2f}%")
    print(f"Bit-Plane Predictor - Best Val Acc: {bp_acc:.2f}%")
    print(f"\nModels saved in: {SAVE_DIR}")
    print("="*60)

if __name__ == "__main__":
    main()
