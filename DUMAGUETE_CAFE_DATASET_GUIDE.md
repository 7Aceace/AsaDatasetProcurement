# 📋 Dumaguete Cafe Dataset Builder - Step-by-Step Guide

**A Complete Guide to Building Cafe Datasets for Dumaguete City and Nearby Towns**

---

## 🎯 Overview

This guide will walk you through building a comprehensive cafe dataset for Dumaguete City and nearby towns (Valencia, Bacong, Sibulan) using the simplified Dumaguete Cafe Builder. The dataset is optimized for machine learning model training and recommendation systems.

---

## 📋 Prerequisites

### System Requirements
- **Operating System**: Windows 10/11, macOS, or Linux
- **Python**: Version 3.8 or higher
- **Internet Connection**: Required for API access
- **Disk Space**: At least 100MB free space

### Optional Requirements
- **Google Places API Key**: For enhanced data with ratings and reviews
- **Text Editor**: For configuration (VS Code, Notepad++, etc.)

---

## 🛠 Installation Steps

### Step 1: Verify Python Installation

Open your terminal/command prompt and check Python version:

```bash
python --version
```

**Expected Output**: `Python 3.8.x` or higher

If Python is not installed, download from: https://python.org/downloads/

### Step 2: Navigate to Project Directory

```bash
cd Asa
```

### Step 3: Install Required Dependencies

```bash
pip install pandas httpx rich
```

**What this installs**:
- `pandas`: Data manipulation and CSV export
- `httpx`: HTTP client for API requests
- `rich`: Beautiful console output and progress bars

### Step 4: Verify Installation

```bash
python -c "import pandas, httpx, rich; print('✅ All dependencies installed successfully')"
```

---

## 🔑 API Key Setup (Optional but Recommended)

### For Google Places API (Recommended for Rich Data):

1. **Go to Google Cloud Console**: https://console.cloud.google.com/
2. **Create a New Project** or select existing one
3. **Enable the Places API**:
   - Go to "APIs & Services" > "Library"
   - Search for "Places API"
   - Click "Enable"
4. **Create API Key**:
   - Go to "APIs & Services" > "Credentials"
   - Click "Create Credentials" > "API Key"
   - Copy the generated key
5. **Secure Your Key** (Important):
   - Click on the key to edit
   - Under "API restrictions", select "Places API"
   - Under "Application restrictions", add your IP or domain

**💡 Tip**: Keep your API key secure and never share it publicly!

---

## 🚀 Running the Cafe Dataset Builder

### Option 1: Using Google Places API (Recommended)

**Command**:
```bash
python scripts/dumaguete_cafe_builder.py --provider google --google-api-key YOUR_API_KEY_HERE
```

**Replace `YOUR_API_KEY_HERE` with your actual Google API key**

**Example**:
```bash
python scripts/dumaguete_cafe_builder.py --provider google --google-api-key AIzaSyBxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

### Option 2: Using OpenStreetMap (Free, No API Key Required)

**Command**:
```bash
python scripts/dumaguete_cafe_builder.py --provider osm
```

### Option 3: Custom Output Location

**Command**:
```bash
python scripts/dumaguete_cafe_builder.py --provider osm --output data/my_dumaguete_cafes.csv
```

### Option 4: Include JSON Export with Metadata

**Command**:
```bash
python scripts/dumaguete_cafe_builder.py --provider google --google-api-key YOUR_KEY --include-json
```

### Option 5: High-Quality Dataset Only

**Command**:
```bash
python scripts/dumaguete_cafe_builder.py --provider google --google-api-key YOUR_KEY --min-quality 0.7
```

---

## 📊 Understanding the Output

### What You'll See During Execution:

1. **Initialization Message**: Shows provider and target areas
2. **Progress Bars**: Real-time progress for each location
3. **Collection Results**: Number of cafes found per area
4. **Duplicate Removal**: Shows how many duplicates were removed
5. **Quality Filtering**: Shows cafes kept after quality check
6. **Summary Table**: Complete statistics and top-rated cafes

### Sample Output:
```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                           Dumaguete Cafe Dataset Builder                                    ┃
┃ Provider: google                                                                            ┃
┃ Target areas: Dumaguete City, Valencia, Bacong, Sibulan                                    ┃
┃ Output: data/dumaguete_cafes.csv                                                            ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

Step 1: Collecting cafe data...
Found 45 cafes in Dumaguete City
Found 12 cafes in Valencia  
Found 8 cafes in Bacong
Found 6 cafes in Sibulan

Step 2: Removing duplicates...
Removed 5 duplicates

Step 3: Filtering by quality...
Kept 58 cafes above quality threshold

Step 4: Exporting data...
✅ Exported 58 cafes to data/dumaguete_cafes.csv
```

---

## 📁 Output Files

### Main Dataset File: `data/dumaguete_cafes.csv`

**Columns Include**:
- `place_id`: Unique identifier
- `name`: Cafe name
- `address`: Full address
- `latitude`, `longitude`: GPS coordinates
- `rating`: Customer rating (0-5 stars)
- `price_level`: Price category (0-4)
- `phone`: Contact phone number
- `website`: Website URL
- `opening_hours`: Operating hours
- `types`: Place categories
- `provider`: Data source (google/osm)
- `data_quality`: Quality score (0-1)

### Optional JSON File: `data/dumaguete_cafes.json`

Contains the same data plus metadata:
- Total cafe count
- Provider distribution
- Export timestamp
- Location coverage

---

## 🎛 Command Options Reference

| Option | Description | Example |
|--------|-------------|---------|
| `--provider` | Data source (google/osm) | `--provider google` |
| `--google-api-key` | Your Google API key | `--google-api-key AIza...` |
| `--output` | Output file path | `--output data/my_cafes.csv` |
| `--include-json` | Also export JSON file | `--include-json` |
| `--min-quality` | Minimum quality score | `--min-quality 0.5` |

---

## 🗺 Coverage Areas

The builder automatically searches these locations:

1. **Dumaguete City** (2km radius)
   - Main urban area
   - Business district
   - University area

2. **Valencia** (1.5km radius)
   - Town center
   - Highway areas

3. **Bacong** (1km radius)
   - Municipal center
   - Coastal areas

4. **Sibulan** (1km radius)
   - Town proper
   - Airport vicinity

---

## 🔧 Troubleshooting

### Common Issues and Solutions:

#### ❌ "Google API key is required"
**Solution**: Add your API key to the command:
```bash
python scripts/dumaguete_cafe_builder.py --provider google --google-api-key YOUR_KEY
```

#### ❌ "Module not found" error
**Solution**: Install missing dependencies:
```bash
pip install pandas httpx rich
```

#### ❌ "Permission denied" error
**Solution**: Check file permissions or run in a different directory:
```bash
python scripts/dumaguete_cafe_builder.py --output ~/Desktop/cafes.csv
```

#### ❌ "No cafes found"
**Solutions**:
1. Check internet connection
2. Try different provider: `--provider osm`
3. Verify API key is correct and has Places API enabled

#### ❌ API quota exceeded
**Solutions**:
1. Wait for quota reset (usually next day)
2. Use OSM provider: `--provider osm`
3. Check Google Cloud Console for quota limits

---

## 📈 Data Quality Guidelines

### Quality Score Explanation:
- **0.0-0.3**: Basic data (name + location only)
- **0.4-0.6**: Good data (+ address, some contact info)
- **0.7-0.8**: High quality (+ ratings, phone, website)
- **0.9-1.0**: Excellent data (all fields complete)

### Recommended Quality Thresholds:
- **Research/Analysis**: `--min-quality 0.3`
- **Business Applications**: `--min-quality 0.5`
- **ML Training**: `--min-quality 0.6`
- **Production Use**: `--min-quality 0.7`

---

## 🤖 Machine Learning Usage

### Loading the Dataset:

```python
import pandas as pd

# Load the dataset
df = pd.read_csv('data/dumaguete_cafes.csv')

# Basic statistics
print(f"Total cafes: {len(df)}")
print(f"Average rating: {df['rating'].mean():.2f}")
print(f"Coverage area: {df['address'].str.contains('Dumaguete').sum()} in Dumaguete City")

# Filter high-quality cafes
high_quality = df[df['data_quality'] >= 0.7]
print(f"High-quality cafes: {len(high_quality)}")
```

### Features for Recommendation Models:
- **Geographic**: `latitude`, `longitude`
- **Quality**: `rating`, `data_quality`
- **Business**: `price_level`, `types`
- **Accessibility**: `phone`, `website` availability
- **Popularity**: Derived from `rating` and review count

---

## 📞 Support & Help

### Getting Help:

1. **Check this guide** for step-by-step instructions
2. **Verify prerequisites** (Python version, dependencies)
3. **Check internet connection** for API access
4. **Validate API key** in Google Cloud Console

### Common Commands Quick Reference:

```bash
# Basic OSM collection (free)
python scripts/dumaguete_cafe_builder.py --provider osm

# Google Places with API key
python scripts/dumaguete_cafe_builder.py --provider google --google-api-key YOUR_KEY

# High-quality dataset with JSON export
python scripts/dumaguete_cafe_builder.py --provider google --google-api-key YOUR_KEY --min-quality 0.7 --include-json

# Custom output location
python scripts/dumaguete_cafe_builder.py --provider osm --output ~/Desktop/my_cafes.csv
```

---

## 📄 Legal & Usage Notes

### Google Places API:
- **Usage Limits**: Check your quota in Google Cloud Console
- **Terms of Service**: Review Google Maps Platform Terms
- **Costs**: Monitor usage to avoid unexpected charges
- **Attribution**: Required for any public use of the data

### OpenStreetMap:
- **License**: Open Database License (ODbL)
- **Attribution**: Required when using OSM data
- **Free Usage**: No API key or costs required
- **Community Data**: Quality may vary by location

### General:
- **Respectful Usage**: Don't overload APIs with excessive requests
- **Data Privacy**: Respect cafe privacy and contact information
- **Research Purpose**: This guide is for educational/research use
- **Commercial Use**: Review respective terms of service

---

## ✅ Success Checklist

Before you start:
- [ ] Python 3.8+ installed
- [ ] Dependencies installed (`pip install pandas httpx rich`)
- [ ] Internet connection active
- [ ] Google API key ready (for Google provider)
- [ ] Output directory accessible

After running:
- [ ] CSV file created in specified location
- [ ] No error messages in console
- [ ] Summary table shows expected cafe count
- [ ] Data quality scores look reasonable
- [ ] File can be opened in Excel/CSV viewer

---

**🎉 Congratulations! You now have a comprehensive cafe dataset for Dumaguete City and nearby towns, ready for analysis and machine learning applications.**

---

*This guide was created for the Dumaguete Cafe Dataset Builder v1.0*
*For technical support or questions, refer to the troubleshooting section above.*
