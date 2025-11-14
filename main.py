import warnings
from batch_processor_fixed_bpp import batch_process_bossbase

warnings.filterwarnings('ignore')

if __name__ == "__main__":
    # Configuration paths
    
    #test_images = r"C:\Users\Mayoo\Downloads\Reversible_Data_Hiding\Reversible_Data_Hiding\Testimages"
    bossbase_dir = r"C:\Users\Mayoo\Downloads\Reversible_Data_Hiding\Reversible_Data_Hiding\datasets\BOSSbase_1.01" 
    output_csv = "cnn_rdhei_results_bossbase_bows2_9000_9500.csv"

    # Run batch processing on selected images batch
    df = batch_process_bossbase(
        test_dir=bossbase_dir,
        output_csv=output_csv,
        batch_num="9000_9500"
    )
    print(f"✓ Saved: {output_csv}")
