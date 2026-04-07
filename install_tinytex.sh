#!/bin/bash

# --- CONFIGURATION ---
# TINYTEX_INSTALLER can be "latest" or a specific release tag
# e.g., "2024.03" or "latest"
export HOME=/home/vscode
export TINYTEX_INSTALLER="${TINYTEX_INSTALLER:-TinyTeX-1}"

BIN_PATH="$HOME/bin"
SHELL_RC="$HOME/.bashrc"

echo "Starting TinyTeX setup..."

# 1. Install Dependencies
# These are required for Perl and SSL communication via tlmgr
echo "Checking system dependencies..."
sudo apt update
sudo apt install -y ghostscript dvipng

# 2. Execute Installation
# We use the -s prefix to the installer to ensure it's a "silent" but standard install
echo "Downloading and installing TinyTeX..."
wget -qO- "https://tinytex.yihui.org/install-bin-unix.sh" | sh


# 4. Update .bashrc
PATH_LINE="export PATH=\"\$PATH:$BIN_PATH\""

if ! grep -qF "$BIN_PATH" "$SHELL_RC"; then
    echo "Updating $SHELL_RC..."
    echo "" >> "$SHELL_RC"
    echo "# TinyTeX" >> "$SHELL_RC"
    echo "$PATH_LINE" >> "$SHELL_RC"
    echo "Path successfully added to $SHELL_RC."
else
    echo "TinyTeX path is already configured in $SHELL_RC."
fi

# 5. Finalize Session
# Get the directory
TINYTEX_BIN=$(find $HOME/.TinyTeX -name "pdflatex" -printf '%h\n' | head -n 1)

# Add it to the very top of .bashrc
if [ -n "$TINYTEX_BIN" ]; then
    echo "export PATH=\"$TINYTEX_BIN:\$PATH\"" >> ~/.bashrc
    echo "Permanent path added. Restart your terminal or run 'source ~/.bashrc'"
fi
echo "--- Verification ---"
if command -v tlmgr &> /dev/null; then
    echo "TinyTeX is ready to use."
    tlmgr --version 
else
    echo "Installation finished, but 'tlmgr' is not reachable in the current subshell."
    echo "Try running: source $SHELL_RC"
fi

tlmgr install cm-super type1cm sfmath underscore