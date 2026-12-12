package me.getjump.tachyon

import android.net.wifi.WifiManager
import android.os.Bundle
import android.view.View
import androidx.activity.enableEdgeToEdge
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat

class MainActivity : TauriActivity() {
  private var multicast: WifiManager.MulticastLock? = null

  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    val content = findViewById<View>(android.R.id.content)
    ViewCompat.setOnApplyWindowInsetsListener(content) { view, insets ->
      val keyboard = insets.getInsets(WindowInsetsCompat.Type.ime()).bottom
      view.setPadding(0, 0, 0, keyboard)
      insets
    }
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
