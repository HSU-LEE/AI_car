# Shared setup for every .command file under Commands/.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1     # Project root, where `aicar` lives.
A=./aicar

ask() { read -r -p "$1" REPLY; echo "$REPLY"; }

# Before anything that moves the car: say what moves, then a yes (as the Menu asks).
moves() {
    echo "  $1"
    local y; read -r -p "  Ready? The car will move [y/N] " y
    case "${y//[[:space:]]/}" in y|Y|yes|ㅛ) ;; *) false ;; esac || { echo "Cancelled"; finish; exit 0; }
}

finish() {
    echo
    read -r -p "Press Enter to close this window..." _
}
