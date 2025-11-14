"""
Test CNN Block Analyzer on sample images
"""
import os
import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cnn_module.block_analyser import CNNBlockAnalyzer

def test_on_image(image_path):
    """Test CNN analyzer on a single image"""
    print(f"\nTesting on: {os.path.basename(image_path)}")
    print("="*60)
    
    # Load image
    img = np.array(Image.open(image_path).convert('L'), dtype=np.uint8)
    print(f"Image shape: {img.shape}")
    
    # Initialize analyzer
    analyzer = CNNBlockAnalyzer(block_size=8)
    
    # Try to load models
    if not analyzer.load_models():
        print("⚠ Models not found, using fallback heuristics")
    
    # Analyze image
    print("\nAnalyzing image...")
    complexity_map, bitplane_map, stats = analyzer.analyze_image(img)
    
    # Print statistics
    print("\nComplexity Distribution:")
    print(f"  Smooth blocks: {stats['complexity_distribution']['smooth']*100:.1f}%")
    print(f"  Edge blocks: {stats['complexity_distribution']['edge']*100:.1f}%")
    print(f"  Complex blocks: {stats['complexity_distribution']['complex']*100:.1f}%")
    
    print(f"\nAverage zero bit-planes per block: {stats['average_zero_planes']:.2f}")
    
    print("\nBit-plane histogram:")
    for bp, count in sorted(stats['bitplane_histogram'].items()):
        print(f"  {bp} planes: {count} blocks")
    
    # Get embedding hints
    hints = analyzer.get_embedding_hints(complexity_map, bitplane_map)
    print(f"\nEmbedding priority map shape: {hints['block_priorities'].shape}")
    print(f"Average priority: {hints['block_priorities'].mean():.2f}")
    
    return complexity_map, bitplane_map, stats

def main():
    print("="*60)
    print("CNN Block Analyzer - Testing")
    print("="*60)
    
    # Test on sample images
    test_images = [
        "./Testimages/Baboon.bmp",
        "./Testimages/Jetplane.tiff",
        "./Testimages/Lena.bmp",
        "./Testimages/Man.tiff",
        "./Testimages/Tiffany.tiff"
    ]
    
    for img_path in test_images:
        if os.path.exists(img_path):
            try:
                test_on_image(img_path)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        else:
            print(f"⚠ File not found: {img_path}")
    
    print("\n" + "="*60)
    print("Testing Complete!")
    print("="*60)

if __name__ == "__main__":
    main()
