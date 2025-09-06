# 🏪 Dumaguete Cafe Dataset Builder

An advanced, ML-ready dataset builder for cafes in Dumaguete City and nearby towns in Negros Oriental, Philippines. This tool creates comprehensive datasets optimized for machine learning model training, particularly for cafe recommendation systems.

## 🎯 Project Overview

This repository provides enhanced scripts for building high-quality cafe datasets with:
- **47+ ML-ready features** per cafe
- **Comprehensive data validation** and quality scoring
- **Multiple data sources** (Google Places API, OpenStreetMap)
- **Advanced geographic analysis** with distance calculations
- **Rich metadata generation** for dataset documentation

## ✨ Key Features

### 🔧 Enhanced Data Collection
- **Google Places API**: Rich business data with ratings, reviews, and service information
- **OpenStreetMap**: Community-sourced data with detailed amenity tags
- **Smart deduplication** based on location and name similarity
- **Comprehensive error handling** and retry mechanisms

### 🧠 Machine Learning Features
- **Location Intelligence**: Distance to university, downtown, city center classification
- **Business Analytics**: Rating categories, review tiers, price level analysis
- **Service Profiling**: Service variety scores, digital presence metrics
- **Temporal Analysis**: Operating patterns, weekend/late hours detection
- **Text Analytics**: Name analysis, chain detection, cuisine classification
- **Quality Metrics**: Data completeness scores, validation flags

### 📊 Data Quality & Validation
- **Quality Scoring**: 0-1 scale based on data completeness and accuracy
- **Completeness Tracking**: Field-by-field completeness analysis
- **Data Type Validation**: Automatic cleaning and standardization
- **Geographic Validation**: Coordinate boundary checking

## 🚀 Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Basic Usage

**Using OpenStreetMap (Free):**
```bash
python scripts/dumaguete_cafe_builder.py --provider osm
```

**Using Google Places API:**
```bash
python scripts/dumaguete_cafe_builder.py --provider google --google-api-key YOUR_API_KEY
```

**Enhanced Options:**
```bash
python scripts/dumaguete_cafe_builder.py \
  --provider osm \
  --output data/my_cafes.csv \
  --include-json \
  --min-quality 0.5
```

### 3. Example Output
The script generates:
- **Enhanced CSV dataset** with 47+ ML features
- **Comprehensive metadata** in JSON format
- **Rich console summary** with quality insights
- **Geographic distribution analysis**

## 📋 Enhanced Data Schema

### Core Identification
- `place_id`: Unique identifier from data provider
- `name`: Business name of the cafe
- `formatted_address`: Complete address string
- `latitude`, `longitude`: Precise geographic coordinates

### Business Metrics
- `rating`: Average customer rating (1-5 scale)
- `price_level`: Price level indicator (1-4 scale)
- `user_ratings_total`: Total number of customer reviews
- `phone`: Contact phone number
- `website`: Business website URL

### Operating Schedule
- `opening_hours_text`: Full operating hours description
- `mon_hours` through `sun_hours`: Individual day schedules

### Service Features
- `delivery`, `takeout`, `dine_in`: Service availability (boolean)
- `wifi`, `parking`, `outdoor_seating`: Amenity availability

### Classification
- `types`: Business category tags
- `cuisine_type`: Food/beverage classification
- `atmosphere`: Ambiance categorization (casual, upscale, etc.)

### Machine Learning Features

#### Location Intelligence
- `is_in_dumaguete_center`: Within 2km of city center (boolean)
- `distance_to_university`: Distance to Silliman University (km)
- `distance_to_downtown`: Distance to downtown area (km)

#### Business Analytics
- `has_reviews`: Has customer review data (boolean)
- `review_count_category`: Categorized review volume
- `rating_category`: Categorized rating level
- `price_category`: Categorized price level

#### Service Profiling
- `service_variety_score`: Ratio of available services (0-1)
- `digital_presence_score`: Online presence indicator (0-1)

#### Temporal Features
- `operates_weekends`: Weekend operation status (boolean)
- `operates_late`: Late hours operation (boolean)
- `total_operating_hours`: Estimated weekly hours

#### Text Analytics
- `name_length`: Character count of business name
- `is_chain`: Likely chain establishment (boolean)
- `has_coffee_in_name`: "Coffee" in business name (boolean)
- `has_cafe_in_name`: "Cafe" in business name (boolean)

#### Quality Metrics
- `data_quality_score`: Overall quality score (0-1)
- `completeness_score`: Data completeness ratio (0-1)

## 🗺️ Geographic Coverage

### Primary Target Areas
- **Dumaguete City**: Main urban center (2km radius)
- **Valencia**: Northern municipality (1.5km radius)
- **Bacong**: Southern municipality (1km radius)
- **Sibulan**: Northern municipality (1km radius)

### Search Optimization
- **Grid-based searching** for comprehensive coverage
- **Multiple search terms** per location
- **Radius optimization** based on population density

## 📁 Output Files

### Dataset Files
- `data/enhanced_dumaguete_cafes.csv`: Main ML-ready dataset
- `data/enhanced_dumaguete_cafes.json`: JSON format with metadata
- `data/enhanced_dumaguete_cafes.metadata.json`: Comprehensive metadata

### Metadata Structure
```json
{
  "dataset_info": {
    "name": "Dumaguete City Cafe Dataset",
    "total_records": 55,
    "total_features": 47,
    "version": "2.0"
  },
  "quality_metrics": {
    "average_quality_score": 0.538,
    "average_completeness": 0.229
  },
  "feature_categories": {
    "identification": [...],
    "ml_location": [...],
    "ml_business": [...]
  }
}
```

## ⚙️ Configuration Options

### Command Line Arguments
- `--provider`: Data source (google, osm)
- `--google-api-key`: Google Places API key
- `--output`: Output CSV file path
- `--include-json`: Generate JSON export
- `--min-quality`: Minimum quality threshold (0.0-1.0)

### Environment Variables
- `GOOGLE_MAPS_API_KEY`: Default API key

## 🔧 Dependencies

### Core Requirements
- `pandas>=2.1.0`: Data manipulation
- `httpx>=0.25.0`: Async HTTP client
- `rich>=13.7.0`: Beautiful console output

### Optional Requirements
- Google Places API key for enhanced data
- Internet connection for data collection

## 🎯 Use Cases

### Machine Learning Applications
- **Cafe Recommendation Systems**: User preference modeling
- **Location Intelligence**: Geographic pattern analysis
- **Business Analytics**: Performance prediction
- **Market Research**: Competitive analysis

### Data Science Projects
- **Geospatial Analysis**: Location-based insights
- **Business Intelligence**: Market understanding
- **Academic Research**: Urban planning studies

## 📊 Quality Insights

The enhanced dataset provides comprehensive quality metrics:
- **Average Quality Score**: 0.538 (0-1 scale)
- **Data Completeness**: 22.9% average field completion
- **Geographic Coverage**: 94.5% within city center
- **Service Information**: Delivery, takeout, dining options tracked

## 🤝 Contributing

Contributions are welcome! Please focus on:
- Additional data sources integration
- Enhanced ML feature engineering
- Improved data validation algorithms
- Extended geographic coverage

## 📜 License

This project is for educational and research purposes. Please respect API terms of service and data usage policies.

---

**Built for ML Excellence** 🚀 | **Optimized for Dumaguete** 🏝️ | **Ready for Production** ⚡