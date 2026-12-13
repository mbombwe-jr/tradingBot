#!/bin/bash
exec > /config/mt5_debug.log 2>&1

echo "--- MT5 Startup Script Started: $(date) ---"

export DISPLAY=:1
export WINEPREFIX="/config/.wine"
export WINEARCH=win64
export WINEDEBUG=-all

# 1. DLL Overrides for MetaEditor and WebView2
# dwrite: Required for WebView2 to render text
# riched20: Required for MetaEditor to save/edit
wine reg add "HKCU\\Software\\Wine\\DllOverrides" /v "riched20" /t REG_SZ /d "n,b" /f
wine reg add "HKCU\\Software\\Wine\\DllOverrides" /v "dwrite" /t REG_SZ /d "n,b" /f

# 2. Set Windows 10/11 Mode (Required for modern MT5)
winecfg -v=win11
sleep 5

TERMINAL_EXE="$WINEPREFIX/drive_c/Program Files/MetaTrader 5/terminal64.exe"

if [ ! -f "$TERMINAL_EXE" ]; then
    echo "--- Phase 1: Installing MetaTrader 5 ---"
    # We install MT5 first. It may attempt to install WebView2 itself.
    wine /defaults/mt5setup.exe /auto
    
    echo "Waiting for MT5 installer to settle (60s)..."
    sleep 60
    # Kill any hung installer windows but keep the wineserver alive
    pkill -f mt5setup.exe || true

    echo "--- Phase 2: Installing WebView2 (with 2-minute timeout) ---"
    # We use 'timeout' to prevent the script from hanging forever
    # WebView2 often "succeeds" but never exits the process.
    timeout 120s wine /defaults/webview2.exe /silent /install || echo "WebView2 installer timed out (this is usually fine)"
    
    sleep 10
    wineserver -k
    sleep 5
fi

# 3. Final Check and Launch
# Wine's MT5 cannot discover a broker by name on a fresh data dir, so resolve the server name to host:port.
# Override with MT5_SERVER_ADDRESS (e.g. 13.244.215.242:443). Resolution uses the public mt5.mtapi.io directory.
resolve_server() {
    if [ -n "$MT5_SERVER_ADDRESS" ]; then
        echo "$MT5_SERVER_ADDRESS"
        return
    fi
    local company="${MT5_SERVER%%-*}"
    curl -fsS -m 20 "https://mt5.mtapi.io/Search?company=$company" 2>/dev/null | python3 -c '
import json, sys
name = sys.argv[1]
try:
    for c in json.load(sys.stdin):
        for r in c.get("results", []):
            if r.get("name") == name and r.get("access"):
                print(r["access"][0]); sys.exit(0)
except Exception:
    pass
sys.exit(1)' "$MT5_SERVER" || echo "$MT5_SERVER"
}

launch_terminal() {
    # Ensure the MQL5 folder is fully writable for the compiler
    chmod -R 777 "$WINEPREFIX/drive_c/Program Files/MetaTrader 5/MQL5" || true
    if [ -n "$MT5_LOGIN" ] && [ -n "$MT5_PASSWORD" ] && [ -n "$MT5_SERVER" ]; then
        # Log in to the broker account from the container env on every start.
        LOGIN_INI="/config/mt5_login.ini"
        SERVER_TARGET="$(resolve_server)"
        ( umask 077; printf '[Common]\nLogin=%s\nPassword=%s\nServer=%s\n\n[Experts]\nEnabled=1\nAllowLiveTrading=1\nAccount=0\n' "$MT5_LOGIN" "$MT5_PASSWORD" "$SERVER_TARGET" > "$LOGIN_INI" )
        echo "Using MT5 login config for account $MT5_LOGIN on $MT5_SERVER ($SERVER_TARGET)"
        wine "$TERMINAL_EXE" "/config:Z:\\config\\mt5_login.ini"
    else
        wine "$TERMINAL_EXE"
    fi
}

# 4. Windows Python + MetaTrader5 package (used by the HTTP bridge the bot container talks to)
PYTHON_VERSION="3.9.13"
MT5_PY_PACKAGE="MetaTrader5==5.0.6231"

install_python() {
    if wine python --version >/dev/null 2>&1; then
        return 0
    fi
    echo "--- Installing Windows Python $PYTHON_VERSION ---"
    curl -fsSL -o /tmp/python-installer.exe "https://www.python.org/ftp/python/$PYTHON_VERSION/python-$PYTHON_VERSION-amd64.exe" &&
        wine /tmp/python-installer.exe /quiet InstallAllUsers=0 PrependPath=1 Include_test=0 Include_doc=0 Include_launcher=0
    rm -f /tmp/python-installer.exe
}

install_mt5_package() {
    if wine python -c "import MetaTrader5" >/dev/null 2>&1; then
        return 0
    fi
    echo "--- Installing $MT5_PY_PACKAGE ---"
    wine python -m pip install --no-cache-dir --disable-pip-version-check "$MT5_PY_PACKAGE"
}

if [ -f "$TERMINAL_EXE" ]; then
    echo "Launching MetaTrader 5..."
    launch_terminal &
    TERMINAL_PID=$!

    install_python || echo "WARNING: Python installation failed"
    install_mt5_package || echo "WARNING: MetaTrader5 package installation failed"

    echo "Starting MT5 bridge on port ${BRIDGE_PORT:-8001}..."
    # Restart the bridge if it dies, for as long as the terminal is alive.
    while kill -0 "$TERMINAL_PID" 2>/dev/null; do
        wine python "Z:\\opt\\bridge\\bridge_server.py"
        echo "Bridge exited, restarting in 3s"
        sleep 3
    done
else
    echo "CRITICAL ERROR: Installation failed. terminal64.exe not found."
    # List files to see where it installed (sometimes it goes to different paths)
    find "$WINEPREFIX/drive_c" -name "terminal64.exe"
fi
