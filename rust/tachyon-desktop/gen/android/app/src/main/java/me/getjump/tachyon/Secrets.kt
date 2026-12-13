package me.getjump.tachyon

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * The user's API keys for cloud models (`src/cloud.rs`): encrypted with an AES
 * key that never leaves the Android Keystore, so the app's files alone, in a
 * backup or on a rooted phone's disk, do not give them away.
 */
object Secrets {
  private const val ALIAS = "tachyon-cloud"
  private const val FILE = "secrets"
  private const val IV = 12

  private fun key(): SecretKey {
    val store = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
    (store.getKey(ALIAS, null) as? SecretKey)?.let { return it }
    val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
    gen.init(
      KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
        .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
        .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
        .setKeySize(256)
        .build()
    )
    return gen.generateKey()
  }

  /** The secret `name`, or null when there is none or it no longer decrypts (a restored backup). */
  fun get(ctx: Context, name: String): String? {
    val saved = ctx.getSharedPreferences(FILE, Context.MODE_PRIVATE).getString(name, null) ?: return null
    return try {
      val bytes = Base64.decode(saved, Base64.NO_WRAP)
      val c = Cipher.getInstance("AES/GCM/NoPadding")
      c.init(Cipher.DECRYPT_MODE, key(), GCMParameterSpec(128, bytes, 0, IV))
      String(c.doFinal(bytes, IV, bytes.size - IV), Charsets.UTF_8)
    } catch (e: Exception) {
      null
    }
  }

  /** Saves `value` as `name`; null or empty removes it. */
  fun set(ctx: Context, name: String, value: String?) {
    val prefs = ctx.getSharedPreferences(FILE, Context.MODE_PRIVATE).edit()
    if (value.isNullOrEmpty()) {
      prefs.remove(name).commit()
      return
    }
    val c = Cipher.getInstance("AES/GCM/NoPadding")
    c.init(Cipher.ENCRYPT_MODE, key())
    val out = c.iv + c.doFinal(value.toByteArray(Charsets.UTF_8))
    prefs.putString(name, Base64.encodeToString(out, Base64.NO_WRAP)).commit()
  }
}
