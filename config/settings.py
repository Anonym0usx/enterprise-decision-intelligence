import os

PROJECT_NAME = "Enterprise Decision Intelligence Platform"

AWS_REGION = os.getenv("AWS_REGION", "eu-south-1")

S3_BUCKET = os.getenv(
    "EDIP_S3_BUCKET",
    "edip-nexus-retail-datalake-730335255008"
)

DATA_PREFIXES = {
    "raw": "raw/",
    "processed": "processed/",
    "analytics": "analytics/",
    "reports": "reports/",
}
