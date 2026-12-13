import java.net.URI
import java.security.MessageDigest
import java.util.Properties
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("rust")
}

val tauriProperties = Properties().apply {
    val propFile = file("tauri.properties")
    if (propFile.exists()) {
        propFile.inputStream().use { load(it) }
    }
}

val keystoreProperties = Properties().apply {
    val propFile = rootProject.file("keystore.properties")
    if (propFile.exists()) {
        propFile.inputStream().use { load(it) }
    }
}

fun keystoreProperty(key: String): String =
    keystoreProperties.getProperty(key) ?: error("keystore.properties has no $key")

android {
    compileSdk = 36
    namespace = "me.getjump.tachyon"
    if (!keystoreProperties.isEmpty) {
        signingConfigs {
            create("release") {
                storeFile = rootProject.file(keystoreProperty("storeFile"))
                storePassword = keystoreProperty("storePassword")
                keyAlias = keystoreProperty("keyAlias")
                keyPassword = keystoreProperty("keyPassword")
                enableV1Signing = false
                enableV2Signing = true
                enableV3Signing = true
            }
        }
    }
    defaultConfig {
        manifestPlaceholders["usesCleartextTraffic"] = "false"
        applicationId = "me.getjump.tachyon"
        minSdk = 24
        // At 37 (Android 17) the app needs ACCESS_LOCAL_NETWORK before it may reach the computer's LAN
        // address or find it over mDNS (src/mobile.rs, MainActivity's multicast lock). The manifest
        // declares it, DevicePlugin asks for it ("local_network", the setup page) and mobile.rs names it
        // when pairing or discovery fails without it; raise the target after trying that on Android 17.
        targetSdk = 36
        versionCode = tauriProperties.getProperty("tauri.android.versionCode", "1").toInt()
        versionName = tauriProperties.getProperty("tauri.android.versionName", "1.0")
    }
    buildTypes {
        getByName("debug") {
            manifestPlaceholders["usesCleartextTraffic"] = "true"
            isDebuggable = true
            isJniDebuggable = true
            isMinifyEnabled = false
            packaging {
                jniLibs.keepDebugSymbols.add("*/arm64-v8a/*.so")
                jniLibs.keepDebugSymbols.add("*/armeabi-v7a/*.so")
                jniLibs.keepDebugSymbols.add("*/x86/*.so")
                jniLibs.keepDebugSymbols.add("*/x86_64/*.so")
            }
        }
        getByName("release") {
            if (!keystoreProperties.isEmpty) {
                signingConfig = signingConfigs.getByName("release")
            }
            optimization {
               enable = true
            }
            proguardFiles(
                *fileTree(".") {
                  include("**/*.pro")
                  exclude("build/**")
                }.files.toTypedArray()
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }
    buildFeatures {
        buildConfig = true
    }
    packaging {
        // Compress the native libraries in the APK and let the installer unpack them. Stored, as AGP
        // does for minSdk 23 and up, they make the APK 50 MB, of which 48 MB are two libraries that
        // deflate to 18 MB. The app runs the same; the phone keeps the unpacked libraries next to the APK, so
        // an install takes the compressed size more storage.
        jniLibs.useLegacyPackaging = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget = JvmTarget.JVM_1_8
    }
}

rust {
    rootDirRel = "../../../"
}

// sherpa-onnx's Android library runs Tachy's downloaded voices (src/voice.rs). 1.13 keeps
// espeak-ng, which the Piper voices read with; 2.0 dropped it. Its 38 MB stay out of git: the
// build fetches the release's file once and checks it against this hash.
val sherpaAar = file("libs/sherpa-onnx-static-link-onnxruntime-1.13.8.aar")
val sherpaUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.13.8/sherpa-onnx-static-link-onnxruntime-1.13.8.aar"
val sherpaSha256 = "b22c3fc1b6a45666d28892bb2f7694beeb77a8362d7ebd77c1a5431ec9435471"

/** Downloads [url] to [target] unless it is there with [sha256] already, and checks it. */
abstract class FetchChecked : DefaultTask() {
    @get:Input abstract val url: Property<String>
    @get:Input abstract val sha256: Property<String>
    @get:OutputFile abstract val target: RegularFileProperty

    private fun digest(f: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { input ->
            val buf = ByteArray(1 shl 16)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { b -> "%02x".format(b) }
    }

    @TaskAction
    fun fetch() {
        val f = target.get().asFile
        if (f.exists() && digest(f) == sha256.get()) return
        f.parentFile.mkdirs()
        val part = File(f.path + ".part")
        URI(url.get()).toURL().openStream().use { input -> part.outputStream().use { out -> input.copyTo(out) } }
        val got = digest(part)
        if (got != sha256.get()) {
            part.delete()
            throw GradleException("${f.name}: got sha256 $got, want ${sha256.get()}")
        }
        if (!part.renameTo(f)) throw GradleException("${f.name}: could not move the download into place")
    }
}

val fetchSherpa by tasks.registering(FetchChecked::class) {
    url.set(sherpaUrl)
    sha256.set(sherpaSha256)
    target.set(sherpaAar)
}
tasks.named("preBuild") { dependsOn(fetchSherpa) }

dependencies {
    implementation(files(sherpaAar))
    implementation("androidx.webkit:webkit:1.14.0")
    implementation("androidx.appcompat:appcompat:1.7.1")
    implementation("androidx.activity:activity-ktx:1.10.1")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.lifecycle:lifecycle-process:2.10.0")
    // Tachy's voice conversations with OpenAI's realtime models (TachyTalk): its WebSocket.
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.4")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.0")
}

apply(from = file("tauri.build.gradle.kts"))
