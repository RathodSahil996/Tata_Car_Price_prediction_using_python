import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set professional plotting aesthetics
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 14})

def run_valuation_pipeline(file_path):
    print("=== Step 1: Loading and Preparing Data ===")
    df = pd.read_csv(file_path)
    
    # Calculate the core metric: Depreciation Percentage
    # Formula: ((Ex-Showroom - Resale) / Ex-Showroom) * 100
    df['depreciation_pct'] = ((df['ex_showroom_price_lakh'] - df['resale_price_lakh']) / df['ex_showroom_price_lakh']) * 100
    
    # Calculate Age of the car (Assuming current tracking year context is 2026)
    df['car_age'] = 2026 - df['year']
    
    print(f"Loaded {len(df)} vehicle records successfully.\n")
    return df

def analyze_time_vs_value(df):
    print("=== Step 2: Analyzing Time vs Value (Depreciation Curve) ===")
    
    # Group by age to see the gradual drop-off
    time_decay = df.groupby('car_age').agg(
        avg_resale=('resale_price_lakh', 'mean'),
        avg_depreciation=('depreciation_pct', 'mean'),
        total_cars=('car_id', 'count')
    ).reset_index()
    
    print(time_decay.to_string(index=False, formatters={
        'avg_resale': '{:.2f} Lakh'.format,
        'avg_depreciation': '{:.1f}%'.format
    }))
    
    # Plotting the Depreciation Curve
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=df, x='car_age', y='depreciation_pct', marker='o', errorbar=None, linewidth=2.5)
    plt.title('Tata Vehicles Average Depreciation Curve over Time')
    plt.xlabel('Car Age (Years)')
    plt.ylabel('Average Depreciation (%)')
    plt.xlim(0, df['car_age'].max())
    plt.tight_layout()
    plt.savefig('tata_depreciation_curve.png', dpi=300)
    plt.close()
    print("Success: Saved 'tata_depreciation_curve.png'\n")

def analyze_wear_and_tear(df):
    print("=== Step 3: Analyzing Impact of Mileage (Wear & Tear) ===")
    
    # Define mileage usage bins dynamically using quantiles or custom thresholds
    # Low: < 30k km, Medium: 30k-70k km, High: > 70k km
    bins = [0, 30000, 70000, np.inf]
    labels = ['Low Usage (<30k km)', 'Medium Usage (30k-70k km)', 'High Usage (>70k km)']
    df['usage_segment'] = pd.cut(df['kilometers_driven'], bins=bins, labels=labels)
    
    # Pivot table to see structural impact independent of age
    mileage_matrix = df.groupby(['car_age', 'usage_segment'], observed=False)['resale_price_lakh'].mean().unstack()
    
    print("Average Resale Value (Lakh) by Age and Mileage Segment:")
    print(mileage_matrix.round(2))
    print("")
    
    # Plotting mileage separation distribution
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x='usage_segment', y='depreciation_pct', palette='Set2')
    plt.title('Depreciation Profile Across Mileage Usage Segments')
    plt.xlabel('Usage Category')
    plt.ylabel('Depreciation (%)')
    plt.tight_layout()
    plt.savefig('mileage_impact_analysis.png', dpi=300)
    plt.close()
    print("Success: Saved 'mileage_impact_analysis.png'\n")

def analyze_red_flags(df):
    print("=== Step 4: Quantifying the Accident History Penalty ===")
    
    # Filter out body types to focus on primary categories
    core_bodies = df[df['body_type'].isin(['Hatchback', 'SUV', 'Sedan'])]
    
    # Calculate average depreciation for clean vs accident vehicles across categories
    penalty_analysis = core_bodies.groupby(['body_type', 'accident_history']).agg(
        avg_depreciation=('depreciation_pct', 'mean'),
        avg_price=('resale_price_lakh', 'mean')
    ).reset_index()
    
    # Isolate and calculate the absolute percentage variance/penalty
    pivoted = penalty_analysis.pivot(index='body_type', columns='accident_history', values='avg_depreciation')
    pivoted['accident_penalty_pct_point'] = pivoted[1] - pivoted[0]
    
    print("Accident Depreciation Impact by Body Type:")
    print(pivoted.round(2).rename(columns={0: 'No Accident (%)', 1: 'Has Accident (%)', 'accident_penalty_pct_point': 'Added Penalty (Pts)'}))
    print("")
    
    # Plotting the variance
    plt.figure(figsize=(10, 6))
    sns.barplot(data=penalty_analysis, x='body_type', y='depreciation_pct', hue='accident_history', palette='Set1')
    plt.title('Depreciation Percentage: Clean History vs Accident History')
    plt.xlabel('Body Type')
    plt.ylabel('Average Depreciation Value (%)')
    plt.legend(title='Accident History', labels=['Clean Record', 'Accident Reported'])
    plt.tight_layout()
    plt.savefig('accident_history_penalty.png', dpi=300)
    plt.close()
    print("Success: Saved 'accident_history_penalty.png'\n")

if __name__ == "__main__":
    # Point this to your uploaded file path
    dataset_path = 'TATA_Car_Dataset1.csv'
    
    try:
        cleaned_df = run_valuation_pipeline(dataset_path)
        analyze_time_vs_value(cleaned_df)
        analyze_wear_and_tear(cleaned_df)
        analyze_red_flags(cleaned_df)
        print("=== Complete Portfolio Pipeline Successfully Executed! ===")
    except Exception as e:
        print(f"Execution failed: {e}")