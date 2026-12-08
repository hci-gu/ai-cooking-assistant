# rpi-camera

Turns a Raspberry Pi + USB webcam into a network camera that serves an MJPEG stream:

```
http://cookcam.local:8080/stream     live MJPEG stream (what the assistant reads)
http://cookcam.local:8080/snapshot   single JPEG
http://cookcam.local:8080/state      JSON: resolution, fps, connected clients
http://cookcam.local:8080/           ustreamer's built-in test page
```

The Pi runs no custom code. It runs [ustreamer](https://github.com/pikvm/ustreamer) (from
the PiKVM project, packaged in Raspberry Pi OS) as a systemd service. ustreamer forwards
the webcam's own MJPEG frames, so CPU load stays low and latency is about one frame.

## 1. Flash the SD card (one time, ~10 min)

Use **Raspberry Pi Imager** → *Raspberry Pi OS (other)* → *Raspberry Pi OS Lite (64-bit)*.
Pick it **from Imager's list**. With a downloaded image file ("Use custom"), Imager 2.x grays
out the customisation step. When asked "apply OS customisation settings?", answer **Yes**, and set:

| Setting | Value |
| --- | --- |
| Hostname | `cookcam` → reachable as `cookcam.local` via mDNS |
| Username / password | e.g. `pi` / something |
| Wireless LAN | your Wi-Fi SSID + password + country |
| Services | Enable SSH, preferably with your public key |

> **Wi-Fi names with non-ASCII characters (å, ä, ö, ô, …) don't work from Imager.** Imager
> v2.0.11 writes them garbled ("Gôttlab" became "GÃ´ttlab"), and the Pi never joins. Use
> Ethernet for the first boot, then add the network with `add-wifi.sh` (see Wi-Fi below),
> which handles these names correctly.

Boot the Pi with the webcam plugged in, wait a minute, then from your laptop:

```bash
ssh pi@cookcam.local
```

## 2. Install the camera service

From your laptop, in this folder:

```bash
./deploy.sh pi@cookcam.local
```

This copies the folder to `~/cookcam` on the Pi and runs `install.sh` (it asks for the Pi
user's sudo password), which:
- installs `ustreamer`, `v4l-utils` and `avahi-daemon` (mDNS),
- copies `camera.env` → `/etc/cookcam/camera.env`,
- installs and starts the `cookcam` systemd service (starts on boot, restarts if it crashes),
- turns off Wi-Fi power saving, which otherwise causes multi-second stalls in the stream.

Open http://cookcam.local:8080/ in a browser to check it.

## 3. Tune the camera

Settings are in [`camera.env`](camera.env). Edit it locally and run `./deploy.sh` again.
To see which resolutions and fps your webcam supports in MJPEG:

```bash
ssh pi@cookcam.local '~/cookcam/scripts/list-cameras.sh'
```

Pick a mode the camera supports **as MJPEG**. Otherwise ustreamer has to fall back to
`CAMERA_FORMAT=YUYV` + `CAMERA_ENCODER=CPU`, which costs more CPU and usually gives lower fps.
1280x720 @ 30 fps is a good default. The assistant downsamples for the models anyway.

Bandwidth depends on the camera's JPEG quality, which in HW mode only the camera controls.
The Logitech BRIO at 720p30 measured **~43 Mbit/s (~178 KB/frame)**. If Wi-Fi struggles, halve
it with `CAMERA_FPS=15`. The models only need 5–15 fps.

If you have more than one video device, set `CAMERA_DEVICE` to the stable
`/dev/v4l/by-id/...` path printed by `list-cameras.sh` instead of `/dev/video0`.

## Wi-Fi

- **Ethernet vs Wi-Fi**: NetworkManager brings up both at boot when both are available.
  Ethernet has the lower route metric (100 vs 600), so traffic goes over ethernet when the
  cable is in and over Wi-Fi when it isn't. No switching script is needed. Each interface
  gets its own IP, and `cookcam.local` resolves to whichever one is up.
- **First network**: set in Raspberry Pi Imager (above).
- **Add another network** (e.g. the kitchen you'll demo in) while the Pi is still on your
  current network. It joins automatically when that network is in range:
  ```bash
  ssh pi@cookcam.local 'sudo ~/cookcam/scripts/add-wifi.sh "Kitchen SSID" "password"'
  ```
- **No network you know?** Plug in Ethernet, or take out the SD card and re-run Imager.
  If this happens often, add a fallback hotspot later (e.g. `comitup`, or a
  NetworkManager AP profile with low autoconnect priority).
- **Bandwidth**: 720p30 MJPEG is roughly 15–30 Mbit/s. Use 5 GHz if possible, and keep the
  assistant machine on Ethernet if you can.

## Operations

```bash
ssh pi@cookcam.local
systemctl status cookcam          # is it running?
journalctl -u cookcam -f          # logs
sudo systemctl restart cookcam    # after changing /etc/cookcam/camera.env by hand
curl -s localhost:8080/state      # current resolution / fps / clients
```

## Hardware notes
- Any Pi 3B+ / 4 / 5 / Zero 2 W works, since it only forwards bytes. A Pi 4 or 5 has better Wi-Fi.
- Use a webcam with a wide field of view, and turn off autofocus if you can (it hunts
  constantly when hands move over the counter). `v4l2-ctl -d /dev/video0 --list-ctrls` shows
  the controls. Fixed values can be set with `CAMERA_CONTROLS` in `camera.env`.
