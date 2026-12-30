import os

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
