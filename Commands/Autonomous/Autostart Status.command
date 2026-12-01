#!/bin/bash
# Whether the drive starts by itself at power on and waits for the button (on/off: aicar autostart on|off).
source "$(dirname "$0")/../_common.sh"

$A autostart
finish
