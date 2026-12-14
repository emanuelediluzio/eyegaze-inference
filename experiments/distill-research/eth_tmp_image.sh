#!/bin/bash
# The temporary folder of eth_xgaze.py extract: an APFS sparse image on the HARD DISK (FAT32 takes no file over
# 4 GB), mounted at /Volumes/ETH-XGaze-tmp. It grows as needed up to 100 GB; detach and delete it after the pass.
set -eu
IMG="/Volumes/HARD DISK/eth_xgaze_tmp.sparsebundle"
[ -d "$IMG" ] || hdiutil create -size 100g -type SPARSEBUNDLE -fs APFS -volname ETH-XGaze-tmp "$IMG" > /dev/null
[ -d /Volumes/ETH-XGaze-tmp ] || hdiutil attach "$IMG" -nobrowse < /dev/null > /dev/null
df -h /Volumes/ETH-XGaze-tmp "/Volumes/HARD DISK"
