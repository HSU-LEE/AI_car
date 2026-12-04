#!/bin/bash
# Test steering, then forward and reverse.
source "$(dirname "$0")/../_common.sh"

moves "The wheels turn left and right, then the car drives forward 1.5 s and back 1.5 s at 0.4."
$A test
finish
