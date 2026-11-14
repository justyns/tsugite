# Virtual Linux desktop for the tsugite-computer plugin.
FROM docker.io/library/ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      xvfb openbox x11vnc novnc websockify xdotool scrot x11-utils \
      dbus-x11 at-spi2-core python3 python3-gi gir1.2-atspi-2.0 \
      xterm fonts-dejavu-core ca-certificates curl gpg \
    && curl -fsSL https://packages.mozilla.org/apt/repo-signing-key.gpg -o /etc/apt/keyrings/packages.mozilla.org.asc \
    && gpg --show-keys --with-colons /etc/apt/keyrings/packages.mozilla.org.asc \
      | awk -F: '/^fpr:/ { print $10; exit }' | grep -qx 35BAA0B33E9EB396F59CA838C0BA5CE6DC6315A3 \
    && echo "deb [signed-by=/etc/apt/keyrings/packages.mozilla.org.asc] https://packages.mozilla.org/apt mozilla main" \
      > /etc/apt/sources.list.d/mozilla.list \
    && printf 'Package: *\nPin: origin packages.mozilla.org\nPin-Priority: 1000\n' > /etc/apt/preferences.d/mozilla \
    && apt-get update && apt-get install -y --no-install-recommends firefox \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/share/novnc/vnc.html /usr/share/novnc/index.html \
    && curl -fsSL -o /opt/ublock-origin.xpi \
      https://github.com/gorhill/uBlock/releases/download/1.75.0/uBlock0_1.75.0.firefox.signed.xpi \
    && echo "5b74415860456370644bd80f16125e865b0e6c356bb5dfcfb84069967eaa5287  /opt/ublock-origin.xpi" | sha256sum -c -

RUN useradd -m -s /bin/bash desktop
COPY firefox-policies.json /etc/firefox/policies/policies.json
COPY --chmod=755 entrypoint.sh /usr/local/bin/entrypoint.sh
COPY NOTICE /usr/share/doc/tsugite-computer/NOTICE

USER desktop
WORKDIR /home/desktop
ENV WIDTH=1280 \
    HEIGHT=800 \
    DISPLAY=:1 \
    DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/dbus-session \
    GNOME_ACCESSIBILITY=1 \
    QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1

EXPOSE 6080
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
