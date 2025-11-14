import cv2
import os
import time
import pandas as pd
from tqdm import tqdm
from cnn_rdhei_core_fixed_bpp import CNNEnhancedRDHEI

def batch_process_bossbase(test_dir, output_csv, batch_num):
    """Process batch of images from BOSSbase with fixed BPP."""
    print("\n" + "="*70)
    print(f"CNN-ENHANCED RDHEI - FIXED BPP VERSION ({batch_num})")
    print("="*70 + "\n")
    
    # Load image files by extensions
    image_files = [
        f for f in os.listdir(test_dir)
        if f.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg', '.tiff', '.tif','.pgm'))
    ]
    start_idx, end_idx = map(int, batch_num.split('_'))
    image_files = sorted(image_files)
    image_files = image_files[start_idx:end_idx]

    print(f"Processing: {len(image_files)} images\n")

    system = CNNEnhancedRDHEI(t=4)
    
    results = []
    start_time = time.time()
    
    # Statistics tracking
    total_bpp = 0
    infinite_psnr_count = 0
    successful_embeddings = 0

    for idx, img_name in enumerate(tqdm(image_files, desc="Processing", unit="img")):
        try:
            img_path = os.path.join(test_dir, img_name)
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if image is None or image.size == 0:
                print(f"[{idx+1}] {img_name:30} ERROR: Could not load image")
                continue
            
            image = image.astype('uint8')
            m, n = image.shape
            
            # Skip images that are too small for block processing
            if m < 32 or n < 32:
                print(f"[{idx+1}] {img_name:30} SKIP: Image too small ({m}x{n})")
                continue
            
            result = system.process_image(image)
            
            if result['success']:
                # Handle infinite PSNR for CSV output
                psnr_display = "∞" if result['psnr'] == float('inf') else f"{result['psnr']:.2f}"
                psnr_csv = 999.99 if result['psnr'] == float('inf') else result['psnr']
                
                # Track statistics
                total_bpp += result['bpp']
                if result['psnr'] == float('inf'):
                    infinite_psnr_count += 1
                if result['bpp'] > 0:
                    successful_embeddings += 1
                
                results.append({
                    'image_name': img_name,
                    'image_size': f"{m}x{n}",
                    'embedded_bits': result['embedded_bits'],
                    'capacity_bpp': result['bpp'],
                    'extraction_success': result['extraction_success'],
                    'psnr': psnr_csv,
                    'correlation_h_enc': result['correlation_h_enc'],
                    'correlation_v_enc': result['correlation_v_enc'],
                    'entropy_enc': result['entropy_enc'],
                    'chi2_enc': result['chi2_enc'],
                    'npcr': result['npcr'],
                    'uaci': result['uaci']
                })
                
                # Status display with BPP highlighting
                bpp_status = f"BPP:{result['bpp']:.6f}" if result['bpp'] > 0 else "BPP:0.000000"
                print(f"[{idx+1}] {img_name:30} {bpp_status} PSNR:{psnr_display} Extract:{result['extraction_success']}")
                
            else:
                print(f"[{idx+1}] {img_name:30} ERROR: {result.get('error', 'Processing failed')}")
                
        except Exception as e:
            print(f"[{idx+1}] {img_name:30} EXCEPTION: {str(e)}")
            continue

    # Save results
    if results:
        df = pd.DataFrame(results)
        df.to_csv(output_csv, index=False)
        print(f"\n✓ Results saved to: {output_csv}")
    else:
        print(f"\n✗ No results to save")
        return pd.DataFrame()
    
    elapsed = time.time() - start_time

    # Print comprehensive summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY - FIXED BPP VERSION")
    print("="*70)
    print(f"Total processed: {len(results)}/{len(image_files)} images")
    
    if results:
        print(f"Processing time: {elapsed:.1f}s ({elapsed/len(results):.2f}s/img)")
        
        # BPP Statistics
        avg_bpp = df['capacity_bpp'].mean()
        max_bpp = df['capacity_bpp'].max()
        min_bpp = df['capacity_bpp'].min()
        std_bpp = df['capacity_bpp'].std()
        
        print(f"\nEMBEDDING CAPACITY:")
        print(f"  Average BPP: {avg_bpp:.6f} ± {std_bpp:.6f}")
        print(f"  BPP range: {min_bpp:.6f} - {max_bpp:.6f}")
        print(f"  Successful embeddings: {successful_embeddings}/{len(results)} ({100*successful_embeddings/len(results):.1f}%)")
        
        # PSNR Statistics
        finite_psnr_df = df[df['psnr'] != 999.99]
        # print(f"\nIMAGE QUALITY:")
        # print(f"  Perfect reconstruction (PSNR=∞): {infinite_psnr_count}/{len(df)} ({100*infinite_psnr_count/len(df):.1f}%)")
        
        # if len(finite_psnr_df) > 0:
        #     print(f"  Finite PSNR average: {finite_psnr_df['psnr'].mean():.2f} dB ({len(finite_psnr_df)} images)")
        
        # Extraction success
        extraction_success_count = sum(df['extraction_success'])
        # print(f"  Extraction success: {extraction_success_count}/{len(df)} ({100*extraction_success_count/len(df):.1f}%)")
        
        # # Security metrics
        # print(f"\nSECURITY METRICS:")
        # print(f"  Correlation (H): {df['correlation_h_enc'].mean():.4f} ± {df['correlation_h_enc'].std():.4f}")
        # print(f"  Correlation (V): {df['correlation_v_enc'].mean():.4f} ± {df['correlation_v_enc'].std():.4f}")
        # print(f"  Entropy: {df['entropy_enc'].mean():.2f} ± {df['entropy_enc'].std():.2f}")
        # print(f"  NPCR: {df['npcr'].mean():.2f}% ± {df['npcr'].std():.2f}%")
        # print(f"  UACI: {df['uaci'].mean():.2f}% ± {df['uaci'].std():.2f}%")
        
        # Performance assessment
        # print(f"\nPERFORMANCE ASSESSMENT:")
        # if avg_bpp > 0.001:
        #     print(f"  ✓ Good embedding capacity (BPP > 0.001)")
        # elif avg_bpp > 0:
        #     print(f"  ⚠ Low embedding capacity (BPP > 0 but < 0.001)")
        # else:
        #     print(f"  ✗ No embedding capacity (BPP = 0)")
            
        # if infinite_psnr_count == len(df):
        #     print(f"  ✓ Perfect reversibility (All PSNR = ∞)")
        # elif infinite_psnr_count > len(df) * 0.8:
        #     print(f"  ⚠ Good reversibility ({100*infinite_psnr_count/len(df):.1f}% perfect)")
        # else:
        #     print(f"  ✗ Poor reversibility ({100*infinite_psnr_count/len(df):.1f}% perfect)")
    
    print("="*70 + "\n")

    return df

def quick_test_single_image(image_path):
    """Quick test on a single image for debugging."""
    print(f"\nQuick test on: {os.path.basename(image_path)}")
    print("-" * 50)
    
    try:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print("✗ Could not load image")
            return False
            
        system = CNNEnhancedRDHEI(t=4)
        result = system.process_image(image)
        
        if result['success']:
            psnr_display = "∞" if result['psnr'] == float('inf') else f"{result['psnr']:.2f}"
            print(f"✓ BPP: {result['bpp']:.6f}")
            print(f"✓ PSNR: {psnr_display}")
            print(f"✓ Embedded bits: {result['embedded_bits']}")
            print(f"✓ Extraction: {result['extraction_success']}")
            return result['bpp'] > 0
        else:
            print(f"✗ Processing failed: {result.get('error', 'Unknown error')}")
            return False
            
    except Exception as e:
        print(f"✗ Exception: {str(e)}")
        return False