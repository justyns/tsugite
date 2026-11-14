#!/bin/bash
set -euo pipefail
: "${VNC_PASSWORD:?VNC_PASSWORD must be set}"

dbus-daemon --session --address="$DBUS_SESSION_BUS_ADDRESS" --nofork --nopidfile &
Xvfb "$DISPLAY" -screen 0 "${WIDTH}x${HEIGHT}x24" -dpi 96 -nolisten tcp &

for _ in $(seq 50); do
  xdpyinfo >/dev/null 2>&1 && break
  sleep 0.2
done
xdpyinfo >/dev/null

/usr/libexec/at-spi-bus-launcher --launch-immediately &
openbox &
x11vnc -storepasswd "$VNC_PASSWORD" /tmp/vncpasswd >/dev/null
x11vnc -display "$DISPLAY" -forever -shared -rfbauth /tmp/vncpasswd -quiet -rfbport 5900 &
websockify --web /usr/share/novnc 6080 localhost:5900 &

wait -n
