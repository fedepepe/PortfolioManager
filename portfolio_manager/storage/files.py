"""Excel files of the data and results folders.

The files are saved read-only: Excel opens them in read-only mode, so an open file does not keep it from being saved
again (an editable open file would: "Permission denied"). Within excel_copies_later (an update from the dashboard), they
are written after it, in the background.
"""

import logging
import os
import stat
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pandas as pd

logger = logging.getLogger(__name__)

PD_DATA_TYPES = pd.Series | pd.DataFrame
# writes the files about twice as fast as openpyxl (which still reads them)
EXCEL_WRITER = 'xlsxwriter'

_WRITE_LOCK = threading.Lock()  # one file written at a time
_later = threading.local()  # the copies a thread keeps for later (excel_copies_later)
# writes the copies kept for later, in their order; a server stopping meanwhile finishes them first
_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='excel-copies')


@contextmanager
def excel_copies_later(label: str) -> Iterator[None]:
    """Within it, the Excel copies saved by this thread are kept, then written in the background in their order (also
    when it fails: the copies of the steps done are valid), so the caller does not wait for them; a failed copy is
    logged. The frames saved must not be changed afterwards.
    """
    calls: list[Callable[[], None]] = []
    _later.calls = calls
    try:
        yield
    finally:
        _later.calls = None
        if calls:
            _writer.submit(_write, label, calls)


def _kept_for_later(call: Callable[[], None]) -> bool:
    """Keep a copy for later within excel_copies_later; False otherwise (to be written now)."""
    calls = getattr(_later, 'calls', None)
    if calls is None:
        return False
    calls.append(call)
    return True


def _write(label: str, calls: list[Callable[[], None]]):
    # the copies kept for later, written in the background (see excel_copies_later)
    started = time.perf_counter()
    for call in calls:
        try:
            call()
        except Exception as e:
            logger.warning('An Excel copy of %s was not saved: %s', label, e)
    logger.info('Excel copies of %s saved in %.1f s', label, time.perf_counter() - started)


def to_file_name(file_name: str) -> str:
    """File name without spaces and dots."""
    return file_name.replace(' ', '_').replace('.', '_')


@contextmanager
def _read_only_file(file_path: str) -> Iterator[None]:
    # write a file saved read-only: writable while it is written, read-only again afterwards
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    if os.path.isfile(file_path):
        os.chmod(file_path, stat.S_IREAD | stat.S_IWRITE)
    try:
        yield
    finally:
        if os.path.isfile(file_path):
            os.chmod(file_path, stat.S_IREAD)


def remove_file(file_path: str):
    """Delete a file, also one saved read-only."""
    os.chmod(file_path, stat.S_IREAD | stat.S_IWRITE)
    os.remove(file_path)


def save_stored_to_excel(read: Callable[[], PD_DATA_TYPES], file_name: str, folder_name: str):
    """Save a copy of stored records, read by read (e.g. from the database): within excel_copies_later, both the read
    and the write are done later, in the background, so the read neither slows the caller nor competes with the
    copies being written (a database read in a thread slows down while another thread writes an Excel file).
    """
    if _kept_for_later(lambda: save_df_to_excel(read(), file_name, folder_name)):
        return
    save_df_to_excel(read(), file_name, folder_name)


def save_df_to_excel(df: PD_DATA_TYPES, file_name: str, folder_name: str = None, append: bool = False):
    """Save a frame; with append, merge it into the saved one (new rows win)."""
    if _kept_for_later(lambda: save_df_to_excel(df, file_name, folder_name, append)):
        return
    if folder_name is not None:
        file_path = os.path.abspath(f'{folder_name}/{to_file_name(file_name)}.xlsx')
    else:
        file_path = os.path.abspath(f'{to_file_name(file_name)}.xlsx')
    if append and os.path.isfile(file_path):
        df_old = pd.read_excel(file_path, index_col=0)
        df = pd.concat([df_old, df], axis=0)
        df = df[~df.index.duplicated(keep='last')]
        df = df.sort_index()
    with _WRITE_LOCK, _read_only_file(file_path), pd.ExcelWriter(file_path, mode='w', engine=EXCEL_WRITER) as writer:
        df.to_excel(writer)


def save_df_dict_to_excel(
    df_dict: dict[str, PD_DATA_TYPES], file_name: str, folder_name: str = None, append: bool = False
):
    """Save frames as the sheets of one file; with append, merge them into the saved ones."""
    if _kept_for_later(lambda: save_df_dict_to_excel(df_dict, file_name, folder_name, append)):
        return
    if folder_name is not None:
        file_path = os.path.abspath(f'{folder_name}/{to_file_name(file_name)}.xlsx')
    else:
        file_path = os.path.abspath(f'{to_file_name(file_name)}.xlsx')
    if append and os.path.isfile(file_path):
        df_dict_old = pd.read_excel(file_path, index_col=0, sheet_name=None)
        for df_name, df in df_dict_old.items():
            if df_name in df_dict:
                df_dict[df_name] = pd.concat([df, df_dict[df_name]], axis=0)
                df_dict[df_name] = df_dict[df_name][~df_dict[df_name].index.duplicated(keep='last')]
                df_dict[df_name] = df_dict[df_name].sort_index()
    with _WRITE_LOCK, _read_only_file(file_path), pd.ExcelWriter(file_path, mode='w', engine=EXCEL_WRITER) as writer:
        for df_name, df in df_dict.items():
            if df is not None and isinstance(df, PD_DATA_TYPES):
                df.to_excel(writer, sheet_name=df_name)


def load_df_from_excel(file_name: str, folder_name: str = None) -> pd.DataFrame:
    """Read the first sheet of a file (as saved by save_df_to_excel)."""
    if folder_name is not None:
        file_path = os.path.abspath(f'{folder_name}/{to_file_name(file_name)}.xlsx')
    else:
        file_path = os.path.abspath(f'{to_file_name(file_name)}.xlsx')
    return pd.read_excel(file_path, sheet_name='Sheet1', index_col=0)


def load_df_dict_from_excel(file_name: str, folder_name: str = None) -> dict[str, pd.DataFrame | str]:
    """Read every sheet of a file: sheet name -> frame."""
    if folder_name is not None:
        file_path = os.path.abspath(f'{folder_name}/{to_file_name(file_name)}.xlsx')
    else:
        file_path = os.path.abspath(f'{to_file_name(file_name)}.xlsx')
    return pd.read_excel(f'{file_path}', sheet_name=None, index_col=0)
