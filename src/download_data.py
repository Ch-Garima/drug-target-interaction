"""
Download Davis drug-kinase interaction dataset
"""
import pandas as pd
import numpy as np
import requests
import json
import pickle
from pathlib import Path
from tqdm import tqdm

def download_davis_dataset():
    """
    Download Davis kinase binding affinity dataset
    """
    print("=" * 60)
    print("Downloading Davis Drug-Kinase Dataset")
    print("=" * 60)
    
    # Create directories
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    
    # Base URL for DeepDTA processed data
    base_url = "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/davis/"
    
    files_to_download = {
        'ligands_can.txt': 'text',
        'proteins.txt': 'text',
        'Y': 'binary'
    }
    
    print("\n📥 Downloading dataset files...")
    
    for filename, file_type in files_to_download.items():
        url = base_url + filename
        output_path = f"data/raw/{filename}"
        
        print(f"\n  Downloading {filename}...")
        
        try:
            if file_type == 'binary':
                response = requests.get(url)
                response.raise_for_status()
                with open(output_path, 'wb') as f:
                    f.write(response.content)
            else:
                response = requests.get(url)
                response.raise_for_status()
                with open(output_path, 'w') as f:
                    f.write(response.text)
            
            print(f"  ✅ Saved to {output_path}")
            
        except Exception as e:
            print(f"  ❌ Error downloading {filename}: {e}")
            return False
    
    return True

def process_davis_data():
    """Process Davis dataset into drug-target pairs"""
    print("\n🔧 Processing dataset...")
    
    # Load SMILES (drug molecules) - dictionary format
    print("  Loading SMILES strings...")
    with open('data/raw/ligands_can.txt', 'r') as f:
        smiles_dict = json.load(f)
    
    # Load protein sequences - dictionary format
    print("  Loading protein sequences...")
    with open('data/raw/proteins.txt', 'r') as f:
        proteins_dict = json.load(f)
    
    # Get ordered lists - keys might be protein names or indices
    smiles_list = list(smiles_dict.values())
    proteins_list = list(proteins_dict.values())
    
    smiles_keys = list(smiles_dict.keys())
    proteins_keys = list(proteins_dict.keys())
    
    # Load binding affinity matrix (pickle format)
    print("  Loading affinity matrix...")
    with open('data/raw/Y', 'rb') as f:
        affinity_matrix = pickle.load(f, encoding='latin1')
    
    # Convert to numpy array if needed
    if not isinstance(affinity_matrix, np.ndarray):
        affinity_matrix = np.array(affinity_matrix)
    
    print(f"\n📊 Dataset statistics:")
    print(f"  Drugs (SMILES): {len(smiles_list)}")
    print(f"  Targets (proteins): {len(proteins_list)}")
    print(f"  Affinity matrix shape: {affinity_matrix.shape}")
    print(f"  Affinity range: {affinity_matrix.min():.2f} - {affinity_matrix.max():.2f}")
    
    # Sample protein names
    print(f"\n  Sample protein targets: {proteins_keys[:5]}")
    print(f"  Sample SMILES: {smiles_list[0][:50]}...")
    
    # Convert to drug-target pairs
    drug_target_pairs = []
    
    print("\n🔄 Creating drug-target pairs...")
    
    for i in tqdm(range(len(smiles_list)), desc="Processing"):
        for j in range(len(proteins_list)):
            affinity = affinity_matrix[i, j]
            
            # Davis dataset uses Kd values (nM)
            # Lower Kd = stronger binding
            # Kd < 100nM is considered strong binding
            binding = 1 if affinity < 100 else 0
            
            drug_target_pairs.append({
                'smiles': smiles_list[i],
                'protein_sequence': proteins_list[j],
                'protein_name': proteins_keys[j],
                'affinity_Kd': float(affinity),
                'binding': int(binding),
                'drug_idx': i,
                'target_idx': j
            })
    
    # Create DataFrame
    df = pd.DataFrame(drug_target_pairs)
    
    # Save processed data
    df.to_csv('data/processed/drug_target_pairs.csv', index=False)
    
    print(f"\n✅ Created {len(df):,} drug-target pairs")
    print(f"\nBinding distribution:")
    binding_counts = df['binding'].value_counts()
    print(f"  Strong binding (1): {binding_counts.get(1, 0):,} ({binding_counts.get(1, 0)/len(df)*100:.1f}%)")
    print(f"  Weak/No binding (0): {binding_counts.get(0, 0):,} ({binding_counts.get(0, 0)/len(df)*100:.1f}%)")
    
    print(f"\nAffinity (Kd) statistics:")
    print(df['affinity_Kd'].describe())
    
    print(f"\nSample drug-target pairs:")
    sample_df = df[['protein_name', 'affinity_Kd', 'binding']].head(3)
    for idx, row in sample_df.iterrows():
        print(f"  Target: {row['protein_name']}")
        print(f"  Kd: {row['affinity_Kd']:.2f} nM, Binding: {'Strong' if row['binding']==1 else 'Weak'}")
        print()
    
    # Save summary statistics
    summary = {
        'n_drugs': len(smiles_list),
        'n_targets': len(proteins_list),
        'n_pairs': len(df),
        'n_binding': int((df['binding'] == 1).sum()),
        'n_non_binding': int((df['binding'] == 0).sum()),
        'binding_ratio': float((df['binding'] == 1).mean()),
        'mean_affinity': float(df['affinity_Kd'].mean()),
        'median_affinity': float(df['affinity_Kd'].median()),
        'std_affinity': float(df['affinity_Kd'].std()),
        'min_affinity': float(df['affinity_Kd'].min()),
        'max_affinity': float(df['affinity_Kd'].max())
    }
    
    with open('data/processed/dataset_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"💾 Saved summary to data/processed/dataset_summary.json")
    
    return df

if __name__ == "__main__":
    # Download data
    success = download_davis_dataset()
    
    if success:
        # Process data
        df = process_davis_data()
        
        print("\n" + "=" * 60)
        print("✅ Data download and processing complete!")
        print("=" * 60)
        print("\nFiles created:")
        print("  - data/processed/drug_target_pairs.csv")
        print("  - data/processed/dataset_summary.json")
        print(f"\n🚀 Next step: Run 'python src/create_features.py'")
    else:
        print("\n❌ Data download failed.")
