#!/usr/bin/env bash
# Installs the app on a virtual phone, uses it, and takes pictures. Runs on GitHub: bash android/try.sh APK EXPECTED PROOF
set -e
APK=$(realpath "$1"); WANT=$(realpath "$2"); OUT=$(realpath "$3"); HERE=$(dirname "$(realpath "$0")"); APP=io.github.aeintkyipyarsoe.defectvision
T="$ANDROID_HOME/cmdline-tools/latest/bin"; IMG="system-images;android-35;google_apis;x86_64"; ADB="$ANDROID_HOME/platform-tools/adb"; LOG="$OUT/phone.log"
export ANDROID_AVD_HOME="$HOME/avd"; mkdir -p "$ANDROID_AVD_HOME"
echo 'KERNEL=="kvm", GROUP="kvm", MODE="0666", OPTIONS+="static_node=kvm"' | sudo tee /etc/udev/rules.d/99-kvm.rules >/dev/null
sudo udevadm control --reload-rules; sudo udevadm trigger --name-match=kvm
# GitHub's machine comes nearly full, and the phone needs room.
[ -z "$GITHUB_ACTIONS" ] || sudo rm -rf /usr/share/dotnet /opt/hostedtoolcache/CodeQL "$ANDROID_HOME/ndk"
# This download is over a gigabyte and sometimes arrives broken, so it gets three tries.
for i in 1 2 3; do
  if (yes 2>/dev/null || true) | "$T/sdkmanager" "$IMG" emulator >"$LOG" 2>&1; then break; fi
  if [ "$i" = 3 ]; then echo "Could not download the virtual phone:"; tail -c 600 "$LOG"; exit 1; fi
  sleep 10
done
echo no | "$T/avdmanager" create avd -n phone -k "$IMG" -d pixel_6 --force >>"$LOG" 2>&1
echo "disk.dataPartition.size=4G" >> "$ANDROID_AVD_HOME/phone.avd/config.ini"
"$ANDROID_HOME/emulator/emulator" -avd phone -memory 4096 -no-window -no-audio -no-boot-anim -no-snapshot -no-metrics -gpu swiftshader_indirect >>"$LOG" 2>&1 &
PHONE=$!
for i in $(seq 1 80); do
  if ! kill -0 $PHONE 2>/dev/null; then echo "The virtual phone stopped:"; tail -30 "$LOG"; exit 1; fi
  if [ "$($ADB shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = 1 ]; then break; fi
  if [ "$i" = 80 ]; then echo "The virtual phone never got ready:"; tail -30 "$LOG"; exit 1; fi
  sleep 3
done
trap '$ADB logcat -d > "$OUT/app.log" || true; $ADB emu kill >/dev/null || true' EXIT
open_app() {
  $ADB shell am start -W -n "$APP/.MainActivity"; sleep 6
  PID=$($ADB shell pidof $APP | tr -d '\r'); [ -n "$PID" ] || { echo "The app closed:"; $ADB logcat -b crash -d | tail -40; exit 1; }
  $ADB forward tcp:9333 "localabstract:webview_devtools_remote_$PID"
}
photo() { $ADB exec-out screencap -p > "$OUT/$1.png"; }
on_screen() { $ADB shell dumpsys activity activities | grep -m1 -i topResumedActivity || true; }
leaves_to() { for _ in $(seq 1 15); do sleep 2; on_screen | grep -qi "$1" && return; done; echo "Expected $1, but on the screen is: $(on_screen)"; photo wrong; exit 1; }

$ADB install -r "$APK"; $ADB shell settings put secure immersive_mode_confirmations confirmed
open_app; photo 1-start
node "$HERE/check.mjs" 9333 inspect "$WANT" "$OUT"; photo 2-result
# Saving a report opens Android's own save screen, and Save there writes the file.
node "$HERE/check.mjs" 9333 tap '#findings .downloads a'; leaves_to documentsui; sleep 4; photo 3-save
$ADB shell uiautomator dump /sdcard/ui.xml >/dev/null
read -r X Y < <($ADB shell cat /sdcard/ui.xml | grep -oiE 'text="save"[^>]*bounds="[^"]*"' | grep -oE '\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\]' | tr '][,' '   ' | awk '{print int(($1+$3)/2), int(($2+$4)/2)}')
$ADB shell input tap "$X" "$Y"; leaves_to "$APP"; sleep 3
$ADB shell 'find /sdcard/Download /sdcard/Documents -name "inspection-*.pdf" -size +10k' | grep pdf || { echo "The report was not saved"; exit 1; }
# The camera opens, and giving up leaves no empty photo behind.
node "$HERE/check.mjs" 9333 tap '#camera'; leaves_to camera; $ADB shell input keyevent KEYCODE_BACK; leaves_to "$APP"
if $ADB shell content query --uri content://media/external/images/media --projection _display_name | grep DefectVision; then echo "An empty photo was left behind"; exit 1; fi
# Closed the hard way, then opened again.
$ADB shell am force-stop $APP; open_app; node "$HERE/check.mjs" 9333 saved; node "$HERE/check.mjs" 9333 fits; sleep 3; photo 4-history
$ADB shell settings put system accelerometer_rotation 0; $ADB shell settings put system user_rotation 1; sleep 5; photo 5-sideways
node "$HERE/check.mjs" 9333 fits; $ADB shell settings put system user_rotation 0; sleep 5; node "$HERE/check.mjs" 9333 fits
if $ADB logcat -b crash -d | grep -q "$APP"; then echo "It crashed:"; $ADB logcat -b crash -d | tail -40; exit 1; fi
echo "Android app ok"
