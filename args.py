import argparse


def get_args():
    """Parse command line arguments for training configuration."""
    parser = argparse.ArgumentParser(description='Model training options')
    
    parser.add_argument('-csv_dir', type=str, default='data/CSVs',
                        help='Directory containing CSV files')
    parser.add_argument('-batch_size', type=int, default=32, choices=[16, 32, 64],
                        help='Batch size for training')
    parser.add_argument('-lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('-wd', type=float, default=2e-5,
                        help='Weight decay for L2 regularization')
    parser.add_argument('-epochs', type=float, default=30,
                        help='Number of training epochs')
    parser.add_argument('-out_dir', type=str, default='session',
                        help='Output directory for saving results')
    
    return parser.parse_args()
