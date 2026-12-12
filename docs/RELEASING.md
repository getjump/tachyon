# Releasing

A version tag builds everything into a draft release; a maintainer publishes
it; publishing reaches the desktop app's updater and the package channels.

```text
tag vX.Y.Z
  release.yml   engine archives (6 targets) + desktop bundles (3 targets)
                + Android APK (arm64, built unsigned)
                -> APK signed with the Android keystore
                -> signatures, latest.json, SHA256SUMS, attestations -> draft
maintainer: review the notes, Publish
  in-app updater reads releases/latest/download/latest.json
  distribute.yml   Homebrew formula in the tap
```

## What a release carries

| file | what |
|---|---|
| `tachyon-X.Y.Z-TARGET.tar.gz`, `.zip` on Windows | `bin/tachyon-cli`, `bin/tachyon-worker`; on `aarch64-apple-darwin` also MLX in `lib/` |
| `Tachyon-X.Y.Z-aarch64-apple-darwin.dmg`, `.app.tar.gz` | desktop app for macOS; the `.app.tar.gz` is what the updater installs |
| `Tachyon-X.Y.Z-x86_64-pc-windows-msvc.msi`, `-setup.exe` | desktop app for Windows |
| `Tachyon-X.Y.Z-x86_64-unknown-linux-gnu.AppImage`, `.deb`, `.rpm` | desktop app for Linux |
| `Tachyon-X.Y.Z-android-arm64.apk` | Android app for 64-bit ARM phones, Android 7 or newer, with the model on the phone and the Hexagon NPU libraries |
| `FILE.sig` | minisign signature of FILE by the release key, base64 (Tauri's format) |
| `latest.json` | the updater feed |
| `SHA256SUMS` | checksums of everything above |

The desktop app does not carry the engine. It downloads
`tachyon-X.Y.Z-TARGET` of its own version from the release and checks the
`.sig` against the release key it was built with.

## One-time setup

1. **Release key.** `cargo tauri signer generate -w release.key` (Tauri CLI
   2). Commit the printed public key as `tools/release/release-key.pub`. Keep
   `release.key` and its password offline as well: a lost key means no
   in-app update can reach existing installs, which then have to be
   reinstalled by hand.
2. **Environment `release`**, deployment tags `v*`, secrets
   `TAURI_SIGNING_PRIVATE_KEY` (the content of `release.key`) and
   `TAURI_SIGNING_PRIVATE_KEY_PASSWORD`.
3. **Tap.** A public repository `getjump/homebrew-tap` (another name: set the
   repository variable `HOMEBREW_TAP`). Environment `distribute`, deployment
   tags `v*`, secret `HOMEBREW_TAP_TOKEN`: a fine-grained token with Contents
   read and write on the tap repository only.
4. **Android keystore.** Android installs an update only when it is signed
   by the same key, so this key can never change: with a lost or replaced
   key every user has to uninstall the app, and lose its data, to move on.
   Make it once and keep it offline with its password:

   ```sh
   keytool -genkeypair -keystore tachyon-android.keystore -storetype PKCS12 \
     -alias tachyon -keyalg RSA -keysize 4096 -validity 10000 -dname "CN=Tachyon"
   keytool -list -v -keystore tachyon-android.keystore -alias tachyon | grep SHA256:
   ```

   Commit the certificate's SHA-256 (the `SHA256:` line as keytool prints it) as
   `tools/release/android-cert.sha256`: a release fails unless the APK's
   signer matches it, and users compare it in Obtainium or AppVerifier. Add
   to environment `release` the secrets `ANDROID_KEYSTORE_B64`
   (`base64 < tachyon-android.keystore | gh secret set ANDROID_KEYSTORE_B64 --env release`),
   `ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS` (`tachyon`) and
   `ANDROID_KEY_PASSWORD` (in a PKCS12 keystore, the keystore password).

## A release

1. Set the version in `rust/Cargo.toml` (`[workspace.package]`) and
   `rust/tachyon-desktop/Cargo.toml`; the two must match the tag.
2. `git tag vX.Y.Z && git push origin vX.Y.Z`.
3. Wait for `release`; review the draft's notes and files.
4. Publish. `distribute` updates the tap; installed desktop apps see the
   update within a day (Preferences, Updates, Check now: at once).

A tag with a suffix (`v0.2.0-rc.1`) makes a prerelease: it is built and
signed the same way but reaches neither the updater (GitHub's "latest"
skips prereleases) nor `distribute`. Use one to try the pipeline.

## Android

The `android` job builds for `arm64-v8a` only:
`cargo tauri android build --apk --target aarch64 --features npu`. The
APK carries the model on the phone (llama.cpp, `rust/tachyon-ggml`) and,
with `npu`, the Hexagon NPU libraries, which `rust/tachyon-ggml/hexagon.sh`
builds in the public image `ghcr.io/snapdragon-toolchain/arm64-android`
(about 10 GB; the job frees runner disk first when it is short). The
features are `ANDROID_FEATURES` in `release.yml`: `ondevice` builds without
the Hexagon libraries and skips the image, and `android-collect.sh` then
checks that the APK carries none.

The build job holds no key. It uploads
`Tachyon-X.Y.Z-android-arm64-unsigned.apk`; the `publish` job signs it with
`apksigner` (signature schemes v2 and v3), checks the signer against
`tools/release/android-cert.sha256` and that native libraries stay aligned
to 16 KB pages, and then signs the APK with the release key like every
other file.

The job passes the crate version to Tauri (`--config`; without it Tauri
builds an Android app as version 1.0). Tauri makes it the APK's
`versionName` and derives `versionCode` as major * 1000000 + minor * 1000 +
patch, so a prerelease and its release share a `versionCode`; Android
installs either over the other.
IzzyOnDroid takes an APK of up to 30 MB without asking; `android-collect.sh`
warns above that (the Hexagon libraries are about 8 MB of it).

A signed release build on a workstation: put a `keystore.properties` beside
`rust/tachyon-desktop/gen/android/settings.gradle` (git ignores it) with
`storeFile`, `storePassword`, `keyAlias` and `keyPassword`;
`cargo tauri android build` then signs the release APK with that key (add
`--config '{"version": "X.Y.Z"}'` for the release's version).
Without the file the release APK is unsigned.

## Install paths and macOS

macOS builds carry an ad-hoc signature and are not notarized. The install
script and Homebrew download with curl, which sets no quarantine flag, so
macOS runs the engine and the app without asking. A `.dmg` downloaded in a
browser opens after System Settings, Privacy & Security, Open Anyway. The
in-app updater downloads in-process, without the flag.

The oldest macOS a release supports is `bundle.macOS.minimumSystemVersion`
in `rust/tachyon-desktop/tauri.conf.json`. MLX ships a wheel per macOS
version and its libraries require that version, so `package.sh` refuses a
macOS engine archive whose binaries need a newer macOS than the app declares,
and one whose binaries load a library from outside the archive or keep an
rpath into the build machine. Raise the minimum when the release runner moves
to a newer macOS.
