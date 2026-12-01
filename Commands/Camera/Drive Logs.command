#!/bin/bash
# Drive logs on the Pi (every drive keeps one), and the latest one fetched and shown.
source "$(dirname "$0")/../_common.sh"

$A logs
echo
$A fetch-log latest
finish
