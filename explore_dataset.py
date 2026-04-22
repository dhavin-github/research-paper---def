"""
Dataset Exploration Script - Show dataset structure and statistics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the original dataset
print("=" * 80)
print("DEFORESTATION DETECTION - DATASET EXPLORATION")
print("=" * 80)

try:
    df = pd.read_excel('synthetic_deforestation_dataset.xlsx')
    
    print("\n1. DATASET BASIC INFORMATION")
    print("-" * 80)
    print(f"Total Samples: {len(df)}")
    print(f"Total Features: {len(df.columns)}")
    print(f"Dataset Shape: {df.shape}")
    
    print("\n2. COLUMN NAMES AND DESCRIPTIONS")
    print("-" * 80)
    columns_info = {
        'RED_before': 'Red reflectance value BEFORE deforestation event',
        'NIR_before': 'Near-Infrared reflectance BEFORE deforestation event',
        'RED_after': 'Red reflectance value AFTER deforestation event',
        'NIR_after': 'Near-Infrared reflectance AFTER deforestation event',
        'NDVI_before': 'Normalized Difference Vegetation Index BEFORE event',
        'NDVI_after': 'Normalized Difference Vegetation Index AFTER event',
        'NDVI_diff': 'Difference between BEFORE and AFTER NDVI (indicator of change)',
        'red_nir_ratio_before': 'Ratio of RED to NIR before event',
        'label': 'Target label: 0=Not Deforested, 1=Deforested'
    }
    
    for i, col in enumerate(df.columns, 1):
        print(f"{i}. {col}")
        if col in columns_info:
            print(f"   Description: {columns_info[col]}")
        print()
    
    print("\n3. DATA TYPES")
    print("-" * 80)
    print(df.dtypes)
    
    print("\n4. FIRST 10 SAMPLES")
    print("-" * 80)
    print(df.head(10).to_string(index=True))
    
    print("\n5. STATISTICAL SUMMARY")
    print("-" * 80)
    print(df.describe().to_string())
    
    print("\n6. MISSING VALUES CHECK")
    print("-" * 80)
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("✅ No missing values - Dataset is complete!")
    else:
        print(missing[missing > 0])
    
    print("\n7. CLASS DISTRIBUTION")
    print("-" * 80)
    class_dist = df['label'].value_counts()
    print(f"Not Deforested (0): {class_dist.get(0, 0)} samples ({100*class_dist.get(0, 0)/len(df):.1f}%)")
    print(f"Deforested (1):     {class_dist.get(1, 0)} samples ({100*class_dist.get(1, 0)/len(df):.1f}%)")
    
    print("\n8. VALUE RANGES (Min-Max)")
    print("-" * 80)
    for col in df.columns:
        if col != 'label':
            print(f"{col:25s}: {df[col].min():8.4f} to {df[col].max():8.4f}")
    
    print("\n9. CORRELATION WITH LABEL")
    print("-" * 80)
    correlations = df.corr()['label'].sort_values(ascending=False)
    print(correlations)
    
    print("\n10. KEY STATISTICS FOR DEFORESTED vs NOT DEFORESTED")
    print("-" * 80)
    print("\nDEFORESTED AREAS (Label=1):")
    print(df[df['label'] == 1][['NDVI_diff', 'RED_after', 'NIR_after']].describe().to_string())
    
    print("\n\nNOT DEFORESTED AREAS (Label=0):")
    print(df[df['label'] == 0][['NDVI_diff', 'RED_after', 'NIR_after']].describe().to_string())
    
    # Create visualization
    print("\n11. GENERATING VISUALIZATION...")
    print("-" * 80)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Dataset Distribution and Characteristics', fontsize=16, fontweight='bold')
    
    # Plot 1: Class Distribution
    class_counts = df['label'].value_counts()
    colors = ['#2ecc71', '#e74c3c']
    axes[0, 0].bar(['Not Deforested', 'Deforested'], class_counts.values, color=colors)
    axes[0, 0].set_title('Class Distribution')
    axes[0, 0].set_ylabel('Count')
    for i, v in enumerate(class_counts.values):
        axes[0, 0].text(i, v + 5, str(v), ha='center', fontweight='bold')
    
    # Plot 2: NDVI Difference Distribution
    axes[0, 1].hist(df[df['label'] == 0]['NDVI_diff'], bins=30, alpha=0.6, label='Not Deforested', color='#2ecc71')
    axes[0, 1].hist(df[df['label'] == 1]['NDVI_diff'], bins=30, alpha=0.6, label='Deforested', color='#e74c3c')
    axes[0, 1].set_title('NDVI Difference Distribution')
    axes[0, 1].set_xlabel('NDVI Difference')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].legend()
    
    # Plot 3: Feature Correlation Heatmap
    corr_data = df[['RED_before', 'NIR_before', 'RED_after', 'NIR_after', 'NDVI_diff', 'label']].corr()
    sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1, 0], cbar_kws={'label': 'Correlation'})
    axes[1, 0].set_title('Feature Correlation Matrix')
    
    # Plot 4: Box plot of key features by label
    data_to_plot = [
        df[df['label'] == 0]['NDVI_diff'].values,
        df[df['label'] == 1]['NDVI_diff'].values
    ]
    axes[1, 1].boxplot(data_to_plot, labels=['Not Deforested', 'Deforested'])
    axes[1, 1].set_title('NDVI Difference by Class')
    axes[1, 1].set_ylabel('NDVI Difference')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dataset_exploration.png', dpi=150, bbox_inches='tight')
    print("✅ Visualization saved as 'dataset_exploration.png'")
    
    print("\n" + "=" * 80)
    print("DATASET EXPLORATION COMPLETE!")
    print("=" * 80)

except FileNotFoundError:
    print("❌ Error: synthetic_deforestation_dataset.xlsx not found!")
    print("Please make sure the file is in the current directory.")
except Exception as e:
    print(f"❌ Error: {str(e)}")
