#!/bin/bash
rm -f output.log 2>/dev/null
nohup ./start.sh > ./output.log 2>&1 &
