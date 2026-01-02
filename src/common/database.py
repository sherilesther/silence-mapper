"""Database connection and session management."""
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from contextlib import contextmanager

from ..common.config import settings
from ..common.logger import setup_logger

logger = setup_logger(__name__)

# Create engine
engine = create_engine(
    settings.database_url,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    echo=settings.debug
)

# Session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for ORM models
Base = declarative_base()


@contextmanager
def get_db_session():
    """
    Context manager for database sessions.
    
    Usage:
        with get_db_session() as session:
            session.query(...)
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception as e:
        session.rollback()
        logger.error(f"Database error: {e}")
        raise
    finally:
        session.close()


def init_db():
    """Initialize database (run schema scripts)."""
    from pathlib import Path
    
    schema_path = Path(__file__).parent / "schema.sql"
    
    if not schema_path.exists():
        logger.warning("Schema file not found. Skipping initialization.")
        return
    
    with open(schema_path, 'r') as f:
        schema_sql = f.read()
    
    with engine.connect() as conn:
        # Execute schema (split by ;)
        for statement in schema_sql.split(';'):
            if statement.strip():
                try:
                    conn.execute(statement)
                except Exception as e:
                    logger.error(f"Failed to execute SQL: {e}")
    
    logger.info("Database initialized successfully")
