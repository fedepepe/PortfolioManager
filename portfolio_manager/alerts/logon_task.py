"""The Windows scheduled task that starts the price alert monitor when the user logs in: hidden (pythonw, no console),
as the user (no administrator rights), without time limit, on battery too; at most one copy (the monitor also checks
it, see alerts.monitor). Created and removed with PowerShell (ScheduledTasks module).
"""

import os
import subprocess
import sys

from portfolio_manager.config.settings import PROJECT_DIR

TASK_NAME = 'PortfolioManager price alerts'
RESTART_AFTER_MINUTES = 1  # if the task fails, Windows starts it again after this wait (up to RESTART_COUNT times)
RESTART_COUNT = 999


def quoted(text: str) -> str:
    """A PowerShell string literal (single quotes, which take no special characters)."""
    return "'" + text.replace("'", "''") + "'"


def pythonw_path() -> str:
    """The Python without console of the environment running this code."""
    return os.path.join(os.path.dirname(sys.executable), 'pythonw.exe')


def install_script() -> str:
    """PowerShell commands creating (or replacing) the task, then starting it."""
    return '\n'.join(
        [
            '$ErrorActionPreference = "Stop"',
            '$user = "$env:USERDOMAIN\\$env:USERNAME"',
            f'$action = New-ScheduledTaskAction -Execute {quoted(pythonw_path())} '
            f"-Argument 'tasks.py monitor-alerts' -WorkingDirectory {quoted(PROJECT_DIR)}",
            '$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user',
            '$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) '
            f'-RestartCount {RESTART_COUNT} -RestartInterval (New-TimeSpan -Minutes {RESTART_AFTER_MINUTES}) '
            '-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew',
            '$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited',
            f'Register-ScheduledTask -TaskName {quoted(TASK_NAME)} -Action $action -Trigger $trigger '
            '-Settings $settings -Principal $principal '
            "-Description 'Price alerts of the Portfolio Manager (python tasks.py monitor-alerts)' -Force | Out-Null",
            f'Start-ScheduledTask -TaskName {quoted(TASK_NAME)}',
        ]
    )


def remove_script() -> str:
    """PowerShell commands stopping and removing the task (no task: nothing happens)."""
    name = quoted(TASK_NAME)
    return '\n'.join(
        [
            '$ErrorActionPreference = "Stop"',
            f'if (Get-ScheduledTask -TaskName {name} -ErrorAction SilentlyContinue) {{',
            f'    Stop-ScheduledTask -TaskName {name}',
            f'    Unregister-ScheduledTask -TaskName {name} -Confirm:$false',
            '}',
        ]
    )


def run_powershell(script: str):
    """Run PowerShell commands; RuntimeError with PowerShell's message if they fail."""
    if sys.platform != 'win32':
        raise RuntimeError('Scheduled tasks are only available on Windows')
    result = subprocess.run(
        ['powershell', '-NoProfile', '-NonInteractive', '-Command', script], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())


def install_logon_task():
    """Create (or replace) the task and start the monitor now."""
    run_powershell(install_script())


def remove_logon_task():
    """Stop the monitor started by the task and remove the task."""
    run_powershell(remove_script())
