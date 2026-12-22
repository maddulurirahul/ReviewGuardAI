import subprocess


def run_shell(user_input):
    return subprocess.run(["echo", user_input], shell=False, check=True)
