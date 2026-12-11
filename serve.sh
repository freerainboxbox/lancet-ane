#!/bin/sh
# Start the LANCET Nano ANE server for pi-automode-classifier's classifier decider.
# The extension runs this on the first refused connection to classifier.endpoint, then polls
# /health. It must stay in the foreground: the extension stops it after 5 idle minutes.
exec /Users/michael/Documents/devel/lancet-ane/.venv/bin/python -I \
  /Users/michael/Documents/devel/lancet-ane/server.py \
  --model /Users/michael/Documents/devel/lancet-ane/bundle/model-ane \
  --host 127.0.0.1 --port 2621