#!/bin/bash
# Show every green LED pattern once, with its name. The motor does not move.
source "$(dirname "$0")/../_common.sh"

$A button led-test
finish
