package me.getjump.tachyon

import android.net.wifi.WifiManager
import android.os.Bundle
import android.view.View
import androidx.activity.enableEdgeToEdge
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsAnimationCompat
import androidx.core.view.WindowInsetsCompat
import kotlin.math.max

class MainActivity : TauriActivity() {
  private var multicast: WifiManager.MulticastLock? = null

  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    val content = findViewById<View>(android.R.id.content)

    // The app, not the page, owns the insets: the WebView sits inside the system bars, the cutout
    // and the keyboard, and `mobile.js` zeroes the page's `env(safe-area-inset-*)` to match
    // (`html.native-insets`). The keyboard is part of the bottom edge, not added to the bar below it.
    var animating = false
    ViewCompat.setOnApplyWindowInsetsListener(content) { view, insets ->
      // While the keyboard slides, the animation callback sets the padding on every frame.
      if (!animating) pad(view, insets)
      WindowInsetsCompat.CONSUMED
    }
    ViewCompat.setWindowInsetsAnimationCallback(
      content,
      object : WindowInsetsAnimationCompat.Callback(DISPATCH_MODE_CONTINUE_ON_SUBTREE) {
        override fun onPrepare(animation: WindowInsetsAnimationCompat) {
          if (animation.typeMask and WindowInsetsCompat.Type.ime() != 0) animating = true
        }

        override fun onProgress(
          insets: WindowInsetsCompat,
          runningAnimations: MutableList<WindowInsetsAnimationCompat>,
        ): WindowInsetsCompat {
          if (animating) pad(content, insets)
          return insets
        }

        override fun onEnd(animation: WindowInsetsAnimationCompat) {
          if (!animating || animation.typeMask and WindowInsetsCompat.Type.ime() == 0) return
          animating = false
          ViewCompat.getRootWindowInsets(content)?.let { pad(content, it) }
        }
      },
    )
  }

  private fun pad(view: View, insets: WindowInsetsCompat) {
    val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
    val keyboard = insets.getInsets(WindowInsetsCompat.Type.ime()).bottom
    view.setPadding(bars.left, bars.top, bars.right, max(bars.bottom, keyboard))
  }

  override fun onResume() {
    super.onResume()
    val wifi = applicationContext.getSystemService(WIFI_SERVICE) as? WifiManager
    multicast = wifi?.createMulticastLock("tachyon-mdns")?.apply {
      setReferenceCounted(false)
      acquire()
    }
  }

  override fun onPause() {
    multicast?.takeIf { it.isHeld }?.release()
    multicast = null
    super.onPause()
  }
}
