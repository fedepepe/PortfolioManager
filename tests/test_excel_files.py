import os
import threading

import pandas as pd

from portfolio_manager.storage import files


def test_the_excel_files_are_saved_read_only_and_can_be_saved_again(tmp_path):
    path = tmp_path / 'copy.xlsx'
    files.save_df_to_excel(pd.DataFrame({'a': [1]}), 'copy', folder_name=str(tmp_path))
    assert not os.access(path, os.W_OK)  # Excel opens it in read-only mode
    # saved again over the read-only file, and merged into it
    files.save_df_to_excel(pd.DataFrame({'a': [2]}, index=[1]), 'copy', folder_name=str(tmp_path), append=True)
    assert files.load_df_from_excel('copy', folder_name=str(tmp_path))['a'].tolist() == [1, 2]
    assert not os.access(path, os.W_OK)
    files.save_df_dict_to_excel({'nav': pd.DataFrame({'b': [3]})}, 'sheets', folder_name=str(tmp_path))
    files.save_df_dict_to_excel({'nav': pd.DataFrame({'b': [4]})}, 'sheets', folder_name=str(tmp_path))
    assert not os.access(tmp_path / 'sheets.xlsx', os.W_OK)
    # and deleted
    files.remove_file(str(path))
    assert not path.exists()


def test_the_excel_copies_of_an_update_are_written_after_it_in_the_background_in_order(tmp_path, caplog):
    folder = str(tmp_path)
    with files.excel_copies_later('Portfolio CHF'):
        files.save_df_to_excel(pd.DataFrame({'a': [1]}), 'first', folder_name=folder)
        files.save_df_to_excel(pd.DataFrame({'a': [2]}), 'first', folder_name=folder)  # the later one wins
        files.save_df_dict_to_excel({'nav': pd.DataFrame({'b': [3]})}, 'second', folder_name=folder)
        assert not list(tmp_path.iterdir())  # nothing written meanwhile
    with caplog.at_level('INFO', logger='portfolio_manager.storage.files'):
        _wait_for_excel_copies()
    assert files.load_df_from_excel('first', folder_name=folder)['a'].tolist() == [2]
    assert files.load_df_dict_from_excel('second', folder_name=folder)['nav']['b'].tolist() == [3]
    assert not os.access(tmp_path / 'first.xlsx', os.W_OK)  # read-only, as the others
    assert 'Excel copies of Portfolio CHF saved in' in caplog.text
    files.save_df_to_excel(pd.DataFrame({'a': [4]}), 'third', folder_name=folder)  # outside: written at once
    assert (tmp_path / 'third.xlsx').exists()


def test_the_excel_copies_of_a_failed_update_are_written_and_a_failed_copy_is_logged(tmp_path, caplog):
    folder = str(tmp_path)
    try:
        with files.excel_copies_later('Portfolio CHF'):
            files.save_df_to_excel(pd.DataFrame({'a': [1]}), 'done', folder_name=folder)
            files.save_df_to_excel(pd.DataFrame({'a': [1]}), 'bad', folder_name=str(tmp_path / 'done.xlsx'))
            files.save_df_to_excel(pd.DataFrame({'a': [2]}), 'after', folder_name=folder)
            raise RuntimeError('download failed')
    except RuntimeError:
        pass
    with caplog.at_level('WARNING', logger='portfolio_manager.storage.files'):
        _wait_for_excel_copies()
    assert (tmp_path / 'done.xlsx').exists() and (tmp_path / 'after.xlsx').exists()
    assert 'An Excel copy of Portfolio CHF was not saved' in caplog.text


def test_the_page_is_not_redrawn_when_the_excel_copy_of_saved_tables_is_written(tmp_path, monkeypatch):
    from portfolio_manager.dashboard import data_service
    from portfolio_manager.storage import tables

    monkeypatch.setattr(tables, 'DERIVED_DIR', str(tmp_path / 'derived'))
    results = [('backtests', 'Portfolio CHF', str(tmp_path))]
    files.save_df_to_excel(pd.DataFrame({'a': [1]}), 'Portfolio CHF', folder_name=str(tmp_path))
    before_tables = data_service._version(results)  # saved before the tables: the Excel file's time
    assert float(before_tables) == os.path.getmtime(tmp_path / 'Portfolio_CHF.xlsx')
    tables.save_tables(tables.derived_folder('backtests', 'Portfolio CHF'), {'nav': pd.Series([1.0])})
    version = data_service._version(results)
    os.utime(tmp_path / 'Portfolio_CHF.xlsx', (2e9, 2e9))  # its Excel copy written later
    assert data_service._version(results) == version


def test_the_stored_records_of_a_copy_are_read_in_the_background_with_its_writing(tmp_path):
    folder, reads = str(tmp_path), []

    def read():
        reads.append(threading.current_thread().name)
        return pd.DataFrame({'a': [len(reads)]})

    with files.excel_copies_later('Portfolio CHF'):
        files.save_stored_to_excel(read, 'stored', folder)
        assert reads == []  # not read by the update
    _wait_for_excel_copies()
    assert reads[0].startswith('excel-copies')  # read by the thread writing the copies
    assert files.load_df_from_excel('stored', folder_name=folder)['a'].tolist() == [1]
    files.save_stored_to_excel(read, 'stored', folder)  # outside an update: read and written at once
    assert reads[1] == threading.current_thread().name


def _wait_for_excel_copies():
    # the copies kept for later are written in order: one submitted after them ends after them
    files._writer.submit(lambda: None).result()
