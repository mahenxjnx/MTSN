
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Data directories
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
WEBSITE_DATA_DIR = RAW_DATA_DIR / "website"
PDF_DATA_DIR = RAW_DATA_DIR / "pdfs"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# Company information
COMPANY_NAME = "Motherson"

# Website to collect public information from
COMPANY_WEBSITE = "https://www.motherson.com"

# Application settings
APP_NAME = "Motherson IQ"

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

PDF_DATA_DIR = DATA_DIR / "raw" / "pdfs"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

PDF_DATA_DIR.mkdir(parents=True, exist_ok=True)

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)