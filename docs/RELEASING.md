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
2. Quality gates for every model family the release notes claim (`qwen4`,
   `zaya`): run the reference pass, the quality run and the soak for each as
   the "Release checklist" of `docs/QUALITY.md` spells out, then
   `python3 harness/quality/release_gate.py --claims FAMILIES --reports DIR`
   must exit 0. A family without passing reports is not claimed. These runs
   load real checkpoints, so CI does not run them: they run on a quiet
   maintainer machine, and the reports go to the release review.
3. `git tag vX.Y.Z && git push origin vX.Y.Z`.
4. Wait for `release`; review the draft's notes and files, and the reports
   from step 2.
5. Publish. `distribute` updates the tap; installed desktop apps see the
   update within a day (Settings, Updates, Check now: at once).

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

Release builds for macOS are signed with the project's own self-signed
certificate (below) and are not notarized. The install script and Homebrew
download with curl, which sets no quarantine flag, so macOS runs the engine
and the app without asking. A `.dmg` downloaded in a browser opens after
System Settings, Privacy & Security, Open Anyway. The in-app updater
downloads in-process, without the flag.

**What an ad-hoc signature costs.** macOS keys the Microphone, Accessibility
and Screen Recording grants of an app, and the Keychain access of the API
keys it saved, to its code identity. For an ad-hoc signature that identity is
the hash of the build, so each new build (every in-app update, and every local
rebuild) is a different app to macOS: the old grant stops matching, the
Settings switch can still show it as on, and the microphone delivers silence
without asking again. A build signed with a certificate has an identity that
the next build shares.

**Local builds** sign with any code-signing certificate, the same one every
time:

```sh
security find-identity -v -p codesigning     # the names that can sign
APPLE_SIGNING_IDENTITY="Apple Development: Your Name (TEAMID)" cargo tauri build
```

`APPLE_SIGNING_IDENTITY` replaces the `-` in `tauri.conf.json`
(`bundle.macOS.signingIdentity`), which stays ad-hoc so a checkout builds
without a certificate; keep the certificate's name out of tracked files. A
free Apple Development certificate, or a self-signed code-signing certificate
from Keychain Access, is enough for a workstation. After moving from ad-hoc to
a certificate, or whenever the microphone reads silence although Tachyon is
switched on, remove the stale grant once and allow it again at the next
prompt:

```sh
tccutil reset Microphone me.getjump.tachyon
```

**Release builds** need the same stability for users. The macOS leg of the
`desktop` job in `release.yml` signs with the certificate in the `release`
environment's secrets: `APPLE_CERTIFICATE` (the base64 of the exported
`.p12`), `APPLE_CERTIFICATE_PASSWORD` and `APPLE_SIGNING_IDENTITY`; the job
runs in that environment, so only a `v*` tag reaches them. Without them it
falls back to an ad-hoc signature.

- **Self-signed (the current certificate).** Its SHA-256 is in
  `tools/release/macos-cert.sha256`. `codesign` signs only with a certificate
  trusted for code signing, so the job trusts this one on its throwaway runner
  after checking the fingerprint, and the bundle check
  (`tools/release/check-macos-bundle.sh --cert tools/release/macos-cert.sha256`)
  fails the release if anything else signed it. The designated requirement
  names this certificate, so the grants survive every update for as long as
  the certificate is the same; it is valid for ten years. Apple notarizes only
  Developer ID signatures, so these builds keep the Open Anyway step.
- **Developer ID.** A Developer ID Application certificate, from a paid Apple
  Developer Program membership, replaces it with the same three secrets
  (`APPLE_SIGNING_IDENTITY` is then `Developer ID Application: Name (TEAMID)`);
  with `APPLE_ID`, `APPLE_PASSWORD` (an app-specific password) and
  `APPLE_TEAM_ID` the job also notarizes, which removes the Open Anyway step.
  Moving to it changes the app's identity once: users allow the microphone
  and the other permissions again after that update.

A new self-signed certificate:

```sh
openssl req -x509 -newkey rsa:3072 -sha256 -days 3650 -nodes \
  -keyout key.pem -out cert.pem -subj "/CN=Tachyon Release Signing/O=tachyon" \
  -addext "keyUsage=critical,digitalSignature" \
  -addext "extendedKeyUsage=critical,codeSigning" \
  -addext "basicConstraints=critical,CA:false"
openssl pkcs12 -export -legacy -inkey key.pem -in cert.pem \
  -name "Tachyon Release Signing" -out sign.p12      # asks for the password
printf 'SHA256: %s\n' "$(openssl x509 -in cert.pem -noout -fingerprint -sha256 | sed 's/^.*=//')" \
  > tools/release/macos-cert.sha256
```

Then set the three secrets of the `release` environment
(`gh secret set APPLE_CERTIFICATE --env release < <(base64 -i sign.p12)`, and
likewise the password and `Tachyon Release Signing`), keep `sign.p12` and its
password somewhere safe outside the repository, and delete `key.pem`. A new
certificate is a new identity: like the move to Developer ID, users allow the
permissions once more.

The oldest macOS a release supports is `bundle.macOS.minimumSystemVersion`
in `rust/tachyon-desktop/tauri.conf.json`. MLX ships a wheel per macOS
version and its libraries require that version, so `package.sh` refuses a
macOS engine archive whose binaries need a newer macOS than the app declares,
and one whose binaries load a library from outside the archive or keep an
rpath into the build machine. Raise the minimum when the release runner moves
to a newer macOS.
