"""
Create molecular fingerprints and protein sequence features
"""
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def smiles_to_fingerprint(smiles, radius=2, n_bits=2048):
    """
    Convert SMILES string to Morgan fingerprint (ECFP)
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # Morgan fingerprint (similar to ECFP4)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.array(fp)
    except:
        return None

def smiles_to_descriptors(smiles):
    """
    Calculate molecular descriptors
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        descriptors = {
            'mol_weight': Descriptors.MolWt(mol),
            'logp': Descriptors.MolLogP(mol),
            'h_donors': Descriptors.NumHDonors(mol),
            'h_acceptors': Descriptors.NumHAcceptors(mol),
            'rotatable_bonds': Descriptors.NumRotatableBonds(mol),
            'aromatic_rings': Descriptors.NumAromaticRings(mol),
            'tpsa': Descriptors.TPSA(mol),
        }
        return descriptors
    except:
        return None

def protein_to_features(sequence, k=3):
    """
    Convert protein sequence to k-mer composition features
    k=3 gives 8000 features (20^3 amino acids)
    We'll use a simpler approach: amino acid composition + length
    """
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    
    # Amino acid composition
    composition = {}
    for aa in amino_acids:
        composition[f'aa_{aa}'] = sequence.count(aa) / len(sequence) if len(sequence) > 0 else 0
    
    # Additional features
    composition['length'] = len(sequence)
    composition['charged_ratio'] = sum(sequence.count(aa) for aa in 'DEKR') / len(sequence) if len(sequence) > 0 else 0
    composition['hydrophobic_ratio'] = sum(sequence.count(aa) for aa in 'AILMFWV') / len(sequence) if len(sequence) > 0 else 0
    composition['polar_ratio'] = sum(sequence.count(aa) for aa in 'STNQ') / len(sequence) if len(sequence) > 0 else 0
    
    return composition

def create_features():
    """
    Create feature matrices for drug-target pairs
    """
    print("=" * 60)
    print("Creating Molecular & Protein Features")
    print("=" * 60)
    
    # Load data
    print("\n📂 Loading drug-target pairs...")
    df = pd.read_csv('data/processed/drug_target_pairs.csv')
    print(f"   Loaded {len(df):,} pairs")
    
    # Create output directory
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    
    # 1. DRUG FEATURES
    print("\n🧪 Creating molecular fingerprints...")
    
    # Get unique SMILES
    unique_smiles = df['smiles'].unique()
    print(f"   Processing {len(unique_smiles)} unique molecules...")
    
    # Create fingerprints
    smiles_to_fp = {}
    smiles_to_desc = {}
    
    failed = 0
    for smiles in tqdm(unique_smiles, desc="  Fingerprints"):
        fp = smiles_to_fingerprint(smiles)
        desc = smiles_to_descriptors(smiles)
        
        if fp is not None and desc is not None:
            smiles_to_fp[smiles] = fp
            smiles_to_desc[smiles] = desc
        else:
            failed += 1
    
    print(f"   ✅ Created fingerprints for {len(smiles_to_fp)} molecules")
    if failed > 0:
        print(f"   ⚠️  Failed to process {failed} molecules")
    
    # 2. PROTEIN FEATURES
    print("\n🧬 Creating protein sequence features...")
    
    # Get unique proteins
    unique_proteins = df['protein_sequence'].unique()
    print(f"   Processing {len(unique_proteins)} unique proteins...")
    
    protein_to_feat = {}
    for seq in tqdm(unique_proteins, desc="  Protein features"):
        protein_to_feat[seq] = protein_to_features(seq)
    
    print(f"   ✅ Created features for {len(protein_to_feat)} proteins")
    
    # 3. COMBINE FEATURES FOR EACH PAIR
    print("\n🔗 Combining drug + protein features...")
    
    valid_pairs = []
    drug_features = []
    protein_features = []
    labels = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Processing pairs"):
        smiles = row['smiles']
        seq = row['protein_sequence']
        
        # Skip if fingerprint creation failed
        if smiles not in smiles_to_fp or seq not in protein_to_feat:
            continue
        
        # Drug features: fingerprint + descriptors
        fp = smiles_to_fp[smiles]
        desc = list(smiles_to_desc[smiles].values())
        drug_feat = np.concatenate([fp, desc])
        
        # Protein features
        prot_feat = list(protein_to_feat[seq].values())
        
        drug_features.append(drug_feat)
        protein_features.append(prot_feat)
        labels.append(row['binding'])
        valid_pairs.append(idx)
    
    # Convert to arrays
    X_drug = np.array(drug_features)
    X_protein = np.array(protein_features)
    X_combined = np.hstack([X_drug, X_protein])
    y = np.array(labels)
    
    print(f"\n✅ Created feature matrix:")
    print(f"   Total features: {X_combined.shape[1]:,}")
    print(f"   - Drug features: {X_drug.shape[1]:,} (fingerprint + descriptors)")
    print(f"   - Protein features: {X_protein.shape[1]:,} (composition + properties)")
    print(f"   Valid pairs: {len(valid_pairs):,} / {len(df):,}")
    
    # Save features
    print("\n💾 Saving feature matrices...")
    
    np.save('data/processed/X_combined.npy', X_combined)
    np.save('data/processed/X_drug.npy', X_drug)
    np.save('data/processed/X_protein.npy', X_protein)
    np.save('data/processed/y.npy', y)
    
    # Save valid pair indices
    df_valid = df.iloc[valid_pairs].reset_index(drop=True)
    df_valid.to_csv('data/processed/valid_pairs.csv', index=False)
    
    # Save feature info
    feature_info = {
        'n_drug_features': int(X_drug.shape[1]),
        'n_protein_features': int(X_protein.shape[1]),
        'n_total_features': int(X_combined.shape[1]),
        'n_samples': int(X_combined.shape[0]),
        'n_positive': int(y.sum()),
        'n_negative': int((y == 0).sum()),
        'positive_ratio': float(y.mean())
    }
    
    import json
    with open('data/processed/feature_info.json', 'w') as f:
        json.dump(feature_info, f, indent=2)
    
    print("   ✅ Saved all feature files")
    
    print("\n" + "=" * 60)
    print("✅ Feature creation complete!")
    print("=" * 60)
    
    print(f"\nFeature breakdown:")
    print(f"  Drug fingerprint: 2048 bits")
    print(f"  Drug descriptors: 7 values")
    print(f"  Protein composition: 24 values")
    print(f"  Total: {X_combined.shape[1]} features")
    
    print(f"\nClass distribution:")
    print(f"  Binding: {y.sum():,} ({y.mean()*100:.1f}%)")
    print(f"  Non-binding: {(y==0).sum():,} ({(1-y.mean())*100:.1f}%)")
    
    print(f"\n🚀 Next step: Run 'python src/train_models.py'")

if __name__ == "__main__":
    create_features()
