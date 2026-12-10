"""SQLite database engine and session factory.

The dashboard server reads and writes the database from several threads at once (the pages, the Update button, the
background update of the prices, the rerun of the research). Every connection therefore uses:
- write-ahead logging (WAL): readers and the writer do not block each other, only two writers wait for each other
  (in the default journal mode a long read, e.g. the prices of thousands of listings, blocks every write);
- a busy timeout of BUSY_TIMEOUT_SECONDS: a writer waits that long for another one instead of failing with "database is
  locked" after 5 seconds.
With WAL, SQLite keeps two files next to the database while it is open (portfolio.db-wal and portfolio.db-shm); they
are folded back into it when the last connection closes.

The database was called degiro.db while Degiro was the only broker: it is renamed portfolio.db before the first
connection of a program (rename_former_database).
"""

import logging
import os
import sqlite3
import threading

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker

from portfolio_manager.config.settings import DATA_DIR

logger = logging.getLogger(__name__)

DB_FILE = 'portfolio.db'
FORMER_DB_FILE = 'degiro.db'
DB_PATH = os.path.join(DATA_DIR, DB_FILE)
BUSY_TIMEOUT_SECONDS = 30
# the files of a database in WAL mode: the database, its write-ahead log (it may hold the latest changes: it must keep
# the name of its database) and the shared-memory index
DB_FILE_SUFFIXES = ('', '-wal', '-shm')


class DatabaseInUseError(RuntimeError):
    """The former database cannot be renamed: another program has it open."""


def rename_former_database(folder: str = DATA_DIR) -> bool:
    """Rename the former database (degiro.db, with its -wal and -shm files) to portfolio.db, if there is no
    portfolio.db yet; returns whether it did. DatabaseInUseError (nothing renamed) if another program has it open:
    starting with a new empty database instead would hide all the data.
    """
    new, former = os.path.join(folder, DB_FILE), os.path.join(folder, FORMER_DB_FILE)
    if os.path.exists(new) or not os.path.exists(former):
        return False
    renamed = []
    try:
        for suffix in DB_FILE_SUFFIXES:
            if os.path.exists(former + suffix):
                os.rename(former + suffix, new + suffix)
                renamed.append(suffix)
    except OSError as e:
        for suffix in reversed(renamed):  # back to the former names: the database and its log stay together
            os.rename(new + suffix, former + suffix)
        raise DatabaseInUseError(
            f'{former} cannot be renamed to {DB_FILE}: another program has it open (e.g. a dashboard started before '
            f'the rename). Close it and start again.'
        ) from e
    logger.info('Database renamed from %s to %s', FORMER_DB_FILE, DB_FILE)
    return True


@event.listens_for(Engine, 'connect')
def _set_sqlite_pragmas(dbapi_connection, connection_record):
    """Busy timeout and write-ahead logging for every new SQLite connection (see the module)."""
    if not isinstance(dbapi_connection, sqlite3.Connection):
        return
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute(f'PRAGMA busy_timeout = {BUSY_TIMEOUT_SECONDS * 1000}')
        try:  # kept in the database file once set; needs a moment without other connections the first time
            cursor.execute('PRAGMA journal_mode = WAL')
        except sqlite3.OperationalError as e:
            logger.warning('Database left in its journal mode (write-ahead logging not set): %s', e)
    finally:
        cursor.close()


# creating the engine does not open the database: it is opened at the first query
engine = create_engine(f'sqlite:///{DB_PATH}')


def rename_before_first_connection(db_engine: Engine, folder: str):
    """The former database in the folder renamed before the first connection of the engine, whatever opens it first
    (connecting creates an empty database file when there is none). Checked once; the other threads wait meanwhile.
    """
    lock, checked = threading.Lock(), []

    @event.listens_for(db_engine, 'do_connect')
    def _rename_first(dialect, connection_record, cargs, cparams):
        with lock:
            if not checked:
                rename_former_database(folder)
                checked.append(True)


rename_before_first_connection(engine, DATA_DIR)
# sessions are opened per operation (with SessionLocal() as session: ...), never shared
SessionLocal = sessionmaker(bind=engine, autoflush=False)

Base = declarative_base()
