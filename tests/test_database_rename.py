import shutil
import sqlite3
import sys

import pytest
from sqlalchemy import create_engine, text

from portfolio_manager.storage.db import (
    DatabaseInUseError,
    rename_before_first_connection,
    rename_former_database,
)


def former_database_with_changes_in_its_log(folder):
    """A degiro.db whose latest row is only in its write-ahead log (as left by a program still running): the files of
    an open WAL database copied into the folder.
    """
    source = folder / 'source'
    source.mkdir()
    connection = sqlite3.connect(source / 'degiro.db')
    connection.execute('PRAGMA journal_mode = WAL')
    connection.execute('PRAGMA wal_autocheckpoint = 0')  # the rows stay in the log
    connection.execute('CREATE TABLE t (x INTEGER)')
    connection.execute('INSERT INTO t VALUES (1), (2)')
    connection.commit()
    for suffix in ('', '-wal', '-shm'):
        shutil.copyfile(source / f'degiro.db{suffix}', folder / f'degiro.db{suffix}')
    connection.close()
    return folder


def rows(path) -> list:
    connection = sqlite3.connect(path)
    try:
        return [r[0] for r in connection.execute('SELECT x FROM t ORDER BY x')]
    finally:
        connection.close()


def test_former_database_renamed_with_its_log(tmp_path):
    folder = former_database_with_changes_in_its_log(tmp_path)
    assert (folder / 'degiro.db-wal').stat().st_size > 0
    assert rename_former_database(str(folder))
    assert not (folder / 'degiro.db').exists() and not (folder / 'degiro.db-wal').exists()
    assert rows(folder / 'portfolio.db') == [1, 2]  # the rows of the log too
    assert not rename_former_database(str(folder))  # done once


def test_no_rename_without_former_database_or_with_a_new_one(tmp_path):
    assert not rename_former_database(str(tmp_path))
    (tmp_path / 'degiro.db').write_bytes(b'former')
    (tmp_path / 'portfolio.db').write_bytes(b'new')
    assert not rename_former_database(str(tmp_path))  # the new database is kept, the former one left alone
    assert (tmp_path / 'degiro.db').read_bytes() == b'former'


@pytest.mark.skipif(sys.platform != 'win32', reason='only Windows refuses to rename an open file')
def test_former_database_open_elsewhere_is_not_renamed(tmp_path):
    other_program = sqlite3.connect(tmp_path / 'degiro.db')
    other_program.execute('CREATE TABLE t (x INTEGER)')
    other_program.commit()
    try:
        with pytest.raises(DatabaseInUseError, match='another program has it open'):
            rename_former_database(str(tmp_path))
        assert (tmp_path / 'degiro.db').exists() and not (tmp_path / 'portfolio.db').exists()
    finally:
        other_program.close()


def test_renamed_before_the_first_connection(tmp_path):
    folder = former_database_with_changes_in_its_log(tmp_path)
    engine = create_engine(f'sqlite:///{folder / "portfolio.db"}')
    rename_before_first_connection(engine, str(folder))
    with engine.connect() as connection:  # without the rename: a new empty database
        assert connection.execute(text('SELECT count(*) FROM t')).scalar() == 2
    engine.dispose()
    assert not (folder / 'degiro.db').exists()
