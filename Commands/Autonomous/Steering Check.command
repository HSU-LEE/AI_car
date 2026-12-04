#!/bin/bash
# Turn the front wheels left, right and back to center once. The motor stays off.
source "$(dirname "$0")/../_common.sh"

moves "The front wheels turn left, right and back to center (the motor stays off)."
$A button sweep-test
finish
