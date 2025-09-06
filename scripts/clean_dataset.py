#!/usr/bin/env python3
"""
Dataset Cleaning and Validation Script for Dumaguete Cafe Dataset
Cleans and validates the collected cafe data for ML training.
"""

import pandas as pd
import numpy as np
import re
from typing import Optional
from pathlib import Path

def clean_text_field(text: Optional[str]) -> Optional[str]:
    """Clean and standardize text fields."""
    if pd.isna(text) or text == "":
        return None
    
    # Convert to string and strip whitespace
    text = str(text).strip()
    
    # Handle special characters - normalize common variations
    text = re.sub(r'[''`]', "'", text)  # Normalize quotes
    text = re.sub(r'["""]', '"', text)  # Normalize double quotes
    text = re.sub(r'[–—]', '-', text)   # Normalize dashes
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    return text if text else None

def clean_phone_number(phone: Optional[str]) -> Optional[str]:
    """Clean and standardize phone numbers."""
    if pd.isna(phone) or phone == "":
        return None
    
    phone = str(phone).strip()
    # Remove any non-digit/non-space/non-dash/non-parenthesis characters
    phone = re.sub(r'[^\d\s\-\(\)\+]', '', phone)
    phone = re.sub(r'\s+', ' ', phone).strip()
    
    return phone if phone else None

def clean_website_url(url: Optional[str]) -> Optional[str]:
    """Clean and validate website URLs."""
    if pd.isna(url) or url == "":
        return None
    
    url = str(url).strip()
    
    # Basic URL validation and cleaning
    if not url.startswith(('http://', 'https://')):
        if url.startswith('www.'):
            url = f'https://{url}'
        elif '.' in url and not url.startswith('//'):
            url = f'https://{url}'
    
    return url if url and len(url) > 7 else None

def clean_hours_field(hours: Optional[str]) -> Optional[str]:
    """Clean opening hours text."""
    if pd.isna(hours) or hours == "":
        return None
    
    hours = str(hours).strip()
    
    # Standardize time formats
    hours = re.sub(r'(\d{1,2}):(\d{2})\s*(AM|PM)', r'\1:\2 \3', hours, flags=re.IGNORECASE)
    hours = re.sub(r'(\d{1,2}):(\d{2})\s*–\s*(\d{1,2}):(\d{2})\s*(AM|PM)', 
                   r'\1:\2 \5 – \3:\4 \5', hours, flags=re.IGNORECASE)
    
    return hours if hours else None

def validate_and_clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Comprehensive dataset cleaning and validation."""
    print(f"🧹 Starting dataset cleaning. Initial shape: {df.shape}")
    
    # Remove completely empty rows
    df = df.dropna(how='all').copy()
    print(f"   Removed empty rows. New shape: {df.shape}")
    
    # Clean text fields
    text_columns = ['name', 'formatted_address', 'types', 'cuisine_type', 'atmosphere']
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].apply(clean_text_field)
    
    # Clean phone numbers
    if 'phone' in df.columns:
        df['phone'] = df['phone'].apply(clean_phone_number)
    
    # Clean website URLs
    if 'website' in df.columns:
        df['website'] = df['website'].apply(clean_website_url)
    
    # Clean opening hours
    hours_columns = [col for col in df.columns if 'hours' in col.lower()]
    for col in hours_columns:
        df[col] = df[col].apply(clean_hours_field)
    
    # Validate and clean numeric columns
    numeric_columns = [
        'latitude', 'longitude', 'rating', 'price_level', 'user_ratings_total',
        'data_quality_score', 'completeness_score', 'distance_to_university',
        'distance_to_downtown', 'service_variety_score', 'digital_presence_score',
        'total_operating_hours', 'name_length'
    ]
    
    for col in numeric_columns:
        if col in df.columns:
            # Convert to numeric, coercing errors to NaN
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Validate boolean columns
    boolean_columns = [
        'is_in_dumaguete_center', 'has_reviews', 'operates_weekends', 
        'operates_late', 'is_chain', 'has_coffee_in_name', 'has_cafe_in_name'
    ]
    
    for col in boolean_columns:
        if col in df.columns:
            # Convert to boolean, handling various formats
            df[col] = df[col].astype(str).str.lower().map({
                'true': True, 'false': False, '1': True, '0': False,
                'yes': True, 'no': False, 'nan': False
            }).fillna(False)
    
    # Clean categorical columns
    if 'review_count_category' in df.columns:
        valid_categories = ['no_reviews', 'few_reviews', 'moderate_reviews', 'many_reviews', 'very_popular']
        df['review_count_category'] = df['review_count_category'].where(
            df['review_count_category'].isin(valid_categories), 'no_reviews'
        )
    
    if 'rating_category' in df.columns:
        valid_ratings = ['no_rating', 'poor', 'below_average', 'average', 'good', 'excellent']
        df['rating_category'] = df['rating_category'].where(
            df['rating_category'].isin(valid_ratings), 'no_rating'
        )
    
    if 'price_category' in df.columns:
        valid_prices = ['unknown', 'budget', 'moderate', 'expensive', 'luxury']
        df['price_category'] = df['price_category'].where(
            df['price_category'].isin(valid_prices), 'unknown'
        )
    
    # Remove rows with missing essential data
    essential_columns = ['place_id', 'name', 'latitude', 'longitude']
    before_essential = len(df)
    df = df.dropna(subset=essential_columns)
    after_essential = len(df)
    
    if before_essential != after_essential:
        print(f"   Removed {before_essential - after_essential} rows missing essential data")
    
    # Validate coordinate ranges
    df = df[
        (df['latitude'].between(-90, 90)) & 
        (df['longitude'].between(-180, 180))
    ]
    
    # Validate ratings (should be 1-5 or NaN)
    df.loc[~df['rating'].between(1, 5), 'rating'] = np.nan
    
    # Validate price levels (should be 0-4 or NaN)
    df.loc[~df['price_level'].between(0, 4), 'price_level'] = np.nan
    
    # Sort by data quality score and name for consistency
    df = df.sort_values(['data_quality_score', 'name'], ascending=[False, True])
    
    # Reset index
    df = df.reset_index(drop=True)
    
    print(f"✅ Dataset cleaning complete. Final shape: {df.shape}")
    return df

def generate_data_summary(df: pd.DataFrame) -> dict:
    """Generate comprehensive data summary for the cleaned dataset."""
    summary = {
        'total_cafes': len(df),
        'geographic_coverage': {
            'dumaguete_city': len(df[df['formatted_address'].str.contains('Dumaguete City', na=False)]),
            'valencia': len(df[df['formatted_address'].str.contains('Valencia', na=False)]),
            'sibulan': len(df[df['formatted_address'].str.contains('Sibulan', na=False)]),
            'bacong': len(df[df['formatted_address'].str.contains('Bacong', na=False)])
        },
        'data_quality': {
            'avg_quality_score': df['data_quality_score'].mean(),
            'avg_completeness': df['completeness_score'].mean(),
            'high_quality_cafes': len(df[df['data_quality_score'] >= 0.8])
        },
        'business_info': {
            'with_ratings': len(df[df['rating'].notna()]),
            'with_reviews': len(df[df['has_reviews'] == True]),
            'with_phone': len(df[df['phone'].notna()]),
            'with_website': len(df[df['website'].notna()]),
            'with_hours': len(df[df['opening_hours_text'].notna()])
        },
        'cuisine_distribution': df['cuisine_type'].value_counts().to_dict(),
        'rating_distribution': df['rating_category'].value_counts().to_dict(),
        'price_distribution': df['price_category'].value_counts().to_dict()
    }
    
    return summary

def main():
    """Main cleaning process."""
    input_file = Path("data/google_fixed_cafes.csv")
    output_file = Path("data/dumaguete_cafes_cleaned.csv")
    summary_file = Path("data/dataset_summary.json")
    
    print("🚀 Starting Dumaguete Cafe Dataset Cleaning Process")
    print("=" * 60)
    
    # Load the dataset
    try:
        df = pd.read_csv(input_file)
        print(f"📊 Loaded dataset from {input_file}")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Clean and validate
    df_clean = validate_and_clean_dataframe(df)
    
    # Generate summary
    summary = generate_data_summary(df_clean)
    
    # Save cleaned dataset
    try:
        df_clean.to_csv(output_file, index=False, encoding='utf-8')
        print(f"💾 Saved cleaned dataset to {output_file}")
    except Exception as e:
        print(f"❌ Error saving cleaned dataset: {e}")
        return
    
    # Save summary
    try:
        import json
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"📋 Saved dataset summary to {summary_file}")
    except Exception as e:
        print(f"❌ Error saving summary: {e}")
    
    # Display summary
    print("\n📊 DATASET SUMMARY")
    print("=" * 40)
    print(f"Total Cafes: {summary['total_cafes']}")
    print(f"Average Quality Score: {summary['data_quality']['avg_quality_score']:.3f}")
    print(f"Average Completeness: {summary['data_quality']['avg_completeness']:.3f}")
    print(f"High Quality Cafes (≥0.8): {summary['data_quality']['high_quality_cafes']}")
    
    print(f"\n🗺️ Geographic Distribution:")
    for location, count in summary['geographic_coverage'].items():
        print(f"  {location.replace('_', ' ').title()}: {count}")
    
    print(f"\n📋 Business Information Completeness:")
    for info, count in summary['business_info'].items():
        percentage = (count / summary['total_cafes']) * 100
        print(f"  {info.replace('_', ' ').title()}: {count} ({percentage:.1f}%)")
    
    print(f"\n⭐ Top Cuisine Types:")
    for cuisine, count in list(summary['cuisine_distribution'].items())[:5]:
        print(f"  {cuisine}: {count}")
    
    print("\n✅ Dataset cleaning completed successfully!")
    print(f"Clean dataset available at: {output_file}")

if __name__ == "__main__":
    main()
