SQL_SERVER_CONN = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=localhost\\SQLEXPRESS;"
    "DATABASE=InsuranceAppDB;"
    "Trusted_Connection=yes;"
)

UPLOAD_FOLDER = "uploads"
CHROMA_DIR    = "chroma_db"

EMBED_MODEL          = "nomic-embed-text"
EMBED_WORKERS        = 6
LLM_MODEL            = "llama3"
SIMILARITY_THRESHOLD = 0.75
TOP_K                = 5

SECRET_KEY = "insurance-app-secret-key-change-in-production"

# ── SMTP / Email settings ─────────────────────────────────────────────────────
# Gmail example — use an App Password, NOT your main password.
# Generate one at: https://myaccount.google.com/apppasswords
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_USER = "dattaarjun13@gmail.com"       
SMTP_PASS = "wfvo pkre hwzo qklv"    
SMTP_FROM = "InsuranceIQ <dattaarjun13@gmail.com>"  