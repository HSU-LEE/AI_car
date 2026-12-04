#!/bin/bash
# Runs inside the Lima VM as root: writes hotspot/user/hardware config into the mounted image at /mnt/pi
set -euo pipefail
source "$(dirname "$0")/secrets.env"
R=/mnt/pi; B=$R/boot/firmware

# --- hotspot (NetworkManager) ---
cat > $R/etc/NetworkManager/system-connections/AICAR-AP.nmconnection <<EOF
[connection]
id=AICAR-AP
uuid=$(cat /proc/sys/kernel/random/uuid)
type=wifi
interface-name=wlan0
autoconnect=true
autoconnect-priority=100

[wifi]
mode=ap
ssid=${APSSID:-04}
band=a
channel=36
powersave=2

[wifi-security]
key-mgmt=wpa-psk
proto=rsn
pairwise=ccmp
group=ccmp
pmf=1
psk=$APPW

[ipv4]
method=shared
address1=10.42.0.1/24

[ipv6]
method=disabled
EOF
chmod 600 $R/etc/NetworkManager/system-connections/AICAR-AP.nmconnection

# Wi-Fi power saving off for every network, the USB adapter's too: it delays incoming traffic (SSH, the web view).
mkdir -p $R/etc/NetworkManager/conf.d
cat > $R/etc/NetworkManager/conf.d/wifi-powersave-off.conf <<EOF
[connection]
wifi.powersave=2
EOF

# --- first-boot config via cloud-init ---
cat > $B/user-data <<EOF
#cloud-config
hostname: aicar
manage_etc_hosts: true
timezone: Asia/Seoul
ssh_pwauth: true
users:
- name: pi
  gecos: AICAR
  groups: [adm, dialout, cdrom, audio, users, sudo, video, plugdev, input, gpio, spi, i2c, netdev, render]
  shell: /bin/bash
  sudo: ALL=(ALL) NOPASSWD:ALL
  lock_passwd: false
  passwd: $HASH
runcmd:
- [raspi-config, nonint, do_wifi_country, KR]
- [rfkill, unblock, wifi]
- [systemctl, enable, --now, ssh]
- [nmcli, connection, up, AICAR-AP]
# Faster later boots (as pi/fast_boot.sh): first-boot setup is done, so cloud-init is not needed again, and no
# network wait, Bluetooth, LVM cleanup or automatic apt jobs (they could start in the middle of a drive).
- [systemctl, disable, NetworkManager-wait-online.service, e2scrub_reap.service, bluetooth.service, apt-daily.timer, apt-daily-upgrade.timer, man-db.timer]
- [touch, /etc/cloud/cloud-init.disabled]
EOF
touch $B/ssh

# --- Wi-Fi regulatory domain, I2C/SPI ---
grep -q ieee80211_regdom $B/cmdline.txt || sed -i '1 s/$/ cfg80211.ieee80211_regdom=KR/' $B/cmdline.txt
[ -z "$(tail -c 1 $B/config.txt)" ] || echo >> $B/config.txt      # A last line without its newline would join the next.
grep -q '^dtparam=i2c_arm=on' $B/config.txt || printf '\n# AICAR\ndtparam=i2c_arm=on\n' >> $B/config.txt
grep -q '^dtparam=spi=on' $B/config.txt || printf 'dtparam=spi=on\n' >> $B/config.txt
# Hardware PWM: channel 0 on GPIO18 (steering servo), channel 1 on GPIO13 (motor speed, 20 kHz in car.py). Camera Module 3.
grep -q '^dtoverlay=pwm' $B/config.txt || printf 'dtoverlay=pwm-2chan,pin=18,func=2,pin2=13,func2=4\n' >> $B/config.txt
grep -q '^dtoverlay=imx708' $B/config.txt || printf 'dtoverlay=imx708\n' >> $B/config.txt
grep -q '^# Faster boot (aicar)' $B/config.txt || printf '\n# Faster boot (aicar): no rainbow screen, no Bluetooth (the UART stays free)\ndisable_splash=1\ndtoverlay=disable-bt\n' >> $B/config.txt
rm -f $R/etc/systemd/system/multi-user.target.wants/hciuart.service      # No Bluetooth modem to start (disable-bt).
grep -q '^i2c-dev' $R/etc/modules || echo i2c-dev >> $R/etc/modules

chroot $R systemctl enable ssh avahi-daemon NetworkManager >/dev/null 2>&1

# --- cleanup ---
rm -f $R/usr/sbin/policy-rc.d $R/etc/ssh/ssh_host_*
: > $R/etc/resolv.conf
chroot $R apt-get clean
rm -rf $R/root/.cache $R/tmp/* $R/var/lib/apt/lists/*
echo configured
