#!/bin/bash
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y xvfb x11vnc novnc websockify
export DISPLAY=:99
Xvfb :99 -screen 0 1600x1200x24 -ac &
sleep 2
fluxbox &
sleep 1
x11vnc -display :99 -forever -shared -bg -rfbport 5999
websockify -D --web=/usr/share/novnc/ 6080 localhost:5999

while true; do
  cd /volume/apps/kfusion/build
  ./kfusion-main-openmp --compute-size-ratio 2 --fps 25 --block-read False --input-file /data/midfusion/cup_bottle/2018-08-23.00.raw --mask-rcnn-folder /data/midfusion/cup_bottle/mask_RCNN
  sleep 2
done
