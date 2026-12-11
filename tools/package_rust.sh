#!/bin/bash
# Package the built Rust app the way build.yml publishes it, with the same file names the Python releases used,
# so every older install (Python or Rust) updates itself to it. Run from the repo root after
#   cargo build --release -p rocket-lander -p update-packs   (in rust/)
# Windows (Git Bash): tools/package_rust.sh windows <version>
#   dist/RocketLander-windows.zip, dist/RocketLander-GPU-windows.zip, dist/RocketLander.exe (for 0.5 one-file installs),
#   dist/update/manifest-{win,gpu}.json and their packs. The GPU edition is the same exe under its old name, so its
#   shortcuts keep working; it trains on the CPU until GPU training is ported.
# macOS: tools/package_rust.sh mac <version>
#   dist/RocketLander-mac.zip (what the updater downloads) and dist/RocketLander.dmg
set -euo pipefail
kind=$1
version=$2
rm -rf dist && mkdir -p dist/update
if [ "$kind" = windows ]; then
  zips=()
  exe=rust/target/release/rocket-lander.exe
  for ed in win gpu; do
    name=RocketLander; [ $ed = gpu ] && name=RocketLander-GPU
    mkdir -p "dist/folder/$name"
    cp "$exe" "dist/folder/$name/$name.exe"
    rust/target/release/update-packs "dist/folder/$name" $ed "$name.exe" "$version" dist/update
    (cd dist/folder && 7z a -tzip -mx=9 "../$name-windows.zip" "$name" >/dev/null) &  # both zips at once: ~12 s each
    zips+=($!)
  done
  for z in "${zips[@]}"; do wait "$z"; done
  cp "$exe" dist/RocketLander.exe
else
  app=dist/RocketLander.app
  mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
  cp rust/target/release/rocket-lander "$app/Contents/MacOS/RocketLander"
  mkdir icon.iconset
  for s in 16 32 128 256; do
    sips -z $s $s assets/icon.png --out icon.iconset/icon_${s}x${s}.png >/dev/null
    d=$((s * 2)); sips -z $d $d assets/icon.png --out icon.iconset/icon_${s}x${s}@2x.png >/dev/null
  done
  iconutil -c icns icon.iconset -o "$app/Contents/Resources/icon.icns" && rm -rf icon.iconset
  cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Rocket Lander</string>
  <key>CFBundleDisplayName</key><string>Rocket Lander</string>
  <key>CFBundleIdentifier</key><string>io.github.s1xinch.rocketlander</string>
  <key>CFBundleExecutable</key><string>RocketLander</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
  codesign --force --deep -s - "$app"   # ad-hoc signature: Apple Silicon won't run an unsigned app
  ditto -c -k --keepParent "$app" dist/RocketLander-mac.zip
  mkdir dmg && cp -R "$app" dmg/ && ln -s /Applications dmg/Applications
  hdiutil create -volname "Rocket Lander" -srcfolder dmg -ov -format UDZO dist/RocketLander.dmg
  rm -rf dmg
fi
ls -la dist dist/update
