#!/bin/bash
# Start autonomous driving at course step N.
source "$(dirname "$0")/../_common.sh"

k=$(ask "Start from step number: ")
[[ "$k" =~ ^[1-9][0-9]*$ ]] || { echo "A step number (1, 2, ...) is needed"; finish; exit 1; }
$A go --start "$k"
finish
