
import subprocess
import sys
import time
import socket
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_PATH = ROOT /  "app.py"

HOST = "127.0.0.1"
PORT = 8501
URL = f"http://{HOST}:{PORT}"


def check_port(host, port):
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def main():
    print("=" * 55)
    print("                 BondIQ")
    print("       Illiquid Bond Valuation Engine")
    print("=" * 55)

    if not APP_PATH.exists():
        print(f"ERROR: Application not found at {APP_PATH}")
        sys.exit(1)

    if check_port(HOST, PORT):
        print(f"BondIQ is already running at: {URL}")
        webbrowser.open(URL)
        return

    print("\nStarting BondIQ...")
    print(f"Application: {APP_PATH}")
    print(f"Dashboard: {URL}\n")

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.address", HOST,
        "--server.port", str(PORT),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]

    process = subprocess.Popen(command, cwd=ROOT)

    try:
        for _ in range(30):
            if process.poll() is not None:
                raise RuntimeError("Streamlit stopped unexpectedly.")

            if check_port(HOST, PORT):
                webbrowser.open(URL)
                print(f"BondIQ is running: {URL}")
                break

            time.sleep(1)
        else:
            raise TimeoutError("BondIQ did not start within 30 seconds.")

        process.wait()

    except KeyboardInterrupt:
        print("\nStopping BondIQ...")
        process.terminate()
        process.wait()


if __name__ == "__main__":
    main()
