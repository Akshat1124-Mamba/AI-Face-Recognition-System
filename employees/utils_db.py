import pyodbc
from django.conf import settings
import logging

logger = logging.getLogger(__name__)

def get_contractors_from_external_db():
    """
    Fetches the list of active contractors from the external LABOURWORKS_LIVE DB.
    Returns a list of dicts: [{'code': '...', 'name': '...'}, ...]
    """
    db_config = getattr(settings, 'EXTERNAL_CONTRACTOR_DB', {})
    server = db_config.get('HOST')
    database = db_config.get('NAME')
    username = db_config.get('USER')
    password = db_config.get('PASSWORD')
    driver = db_config.get('DRIVER')
    
    if not server or not username:
        logger.warning("External contractor DB credentials not fully configured in .env.")
        return []

    # Connection string for SQL Server Authentication
    # If using Windows Auth, Trusted_Connection=yes would be needed, but assume SQL Auth based on user/pass.
    conn_str = (
        f"DRIVER={{{driver}}};"
        f"SERVER={server};"
        f"DATABASE={database};"
        f"UID={username};"
        f"PWD={password};"
        f"TrustServerCertificate=yes;"
    )

    try:
        conn = pyodbc.connect(conn_str, timeout=5)
        cursor = conn.cursor()
        
        # Querying the Contractor table for Code and Name
        cursor.execute("SELECT Code, Name FROM Contractor ORDER BY Name ASC")
        rows = cursor.fetchall()
        
        contractors = []
        for row in rows:
            contractors.append({
                'code': str(row[0]).strip() if row[0] else '',
                'name': str(row[1]).strip() if row[1] else ''
            })
            
        conn.close()
        return contractors
        
    except Exception as e:
        logger.error(f"Failed to fetch contractors from {server}: {e}")
        return []
