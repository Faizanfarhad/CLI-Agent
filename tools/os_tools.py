import subprocess 
import os
from pathlib import Path
from typing import Optional

def _run_command(command: list[str], *, no_matches_ok: bool = False) -> str:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 and not (no_matches_ok and result.returncode == 1):
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            detail or f"Command exited with status {result.returncode}: {command[0]}"
        )
    if no_matches_ok and result.returncode == 1:
        return "No matches found."
    return result.stdout or result.stderr or "Command completed successfully."


def grep(command:list):
    """ produce the command in list dont produce the keyword of command ex: "grep" because it is already inbuild ex:- for list it should be ["--help"]  """
    full_command = ["grep"]
    if isinstance(command,list):
        for cm in command:
            full_command.append(cm)
    return _run_command(full_command, no_matches_ok=True)

def find(command:list):
    """ produce the command in list dont produce the keyword of command ex:- for finding the memory.md  just produce ["/mnt/storage","-name","memory.md"]"""
    
    full_command = ["find"]
    if isinstance(command,list):
        for cm in command:
            full_command.append(cm)
    return _run_command(full_command)
    
    
def ls(command: list[str] | None = None):
    """  produce the command in list dont produce the keyword of command if only need to execute ls command then just called it otherwise produce the arguments like ["-la"] """
    full_command = ["ls"]
    if isinstance(command,list):
        for cm in command:
            full_command.append(cm)
    return _run_command(full_command)
    

def pwd(command: list[str] | None = None):
    """ produce the command in list dont produce the keyword of command if only need to execute pwd command then just called it otherwise produce the arguments like ["-L"] """
    full_command = ["pwd"]
    if isinstance(command,list):
        for cm in command:
            full_command.append(cm)
    return _run_command(full_command)
    

def rm(command:Optional[list | None]):
    """ produce the command in list dont produce the keyword of command produce the arguments like ["-r"] or ["-rf"] """
    full_command = ["rm"]
    if isinstance(command,list):
        for cm in command:
            full_command.append(cm)
    return _run_command(full_command)

def mv(command:Optional[list | None]):
    """ produce the command in list dont produce the keyword of command produce the arguments like ["from_here"] to ["there"] """
    full_command = ["mv"]
    if isinstance(command,list):
        for cm in command:
            full_command.append(cm)
    return _run_command(full_command)

def stat(command:Optional[list | None]):
    """ produce the command in list dont produce the keyword of command produce the arguments  """
    full_command = ["stat"]
    if isinstance(command,list):
        for cm in command:
            full_command.append(cm)
    return _run_command(full_command)


def mkdir(command:Optional[list | None]):
    """ produce the command in list dont produce the keyword of command produce the arguments  """
    full_command = ["mkdir"]
    if isinstance(command,list):
        for cm in command:
            full_command.append(cm)
    return _run_command(full_command)

def cat(command:Optional[list | None]):
    """ produce the command in list dont produce the keyword of command produce the arguments  """
    full_command = ["cat"]
    if isinstance(command,list):
        for cm in command:
            full_command.append(cm)
    return _run_command(full_command)

def touch(command:Optional[list | None]):
    """ produce the command in list dont produce the keyword of command produce the arguments  """
    full_command = ["touch"]
    if isinstance(command,list):
        for cm in command:
            full_command.append(cm)
    return _run_command(full_command)


def cd(command: list[str] | None = None):
    """ produce the command in list dont produce the keyword of command if only need to execute cd command then just called it otherwise produce the arguments like [".."] """
    if command:
        os.chdir(command[0])
    return str(Path.cwd())

def get_full_path(suffix_path):
    """ use this func when you need to find full path of the file by providing the suffix path """
    path = Path(suffix_path)
    posfix_path = path.cwd()
    full_path = str(posfix_path)+"/"+suffix_path if suffix_path[0] != "/" else  str(posfix_path) + suffix_path
    return full_path
