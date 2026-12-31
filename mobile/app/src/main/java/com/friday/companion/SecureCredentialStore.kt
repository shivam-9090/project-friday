package com.friday.companion

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** Encrypts string values with a non-exportable Android Keystore key before
 * they touch disk. Originally built for bearer credentials (token,
 * refresh_token, legacy device_key); also used by [SessionStore] to keep
 * the local replay cursor and session/turn identifiers out of plaintext
 * SharedPreferences (mobile/IMPLEMENTATION_TRACKER.md P1 "Encrypted local
 * Room/outbox storage"). Each [prefsName]/[keyAlias] pair is an isolated
 * bucket — a different Keystore key and a different backing file — so
 * rotating or wiping one domain never touches another. */
class SecureCredentialStore(
    context: Context,
    prefsName: String = "baymax_credentials",
    private val keyAlias: String = "baymax.mobile.credentials.v1",
) {
    private val prefs = context.getSharedPreferences(prefsName, Context.MODE_PRIVATE)

    @Synchronized
    private fun secretKey(): SecretKey {
        val keyStore = KeyStore.getInstance(KEYSTORE).apply { load(null) }
        (keyStore.getKey(keyAlias, null) as? SecretKey)?.let { return it }

        return KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, KEYSTORE).run {
            init(
                KeyGenParameterSpec.Builder(
                    keyAlias,
                    KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
                )
                    .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                    .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                    .setKeySize(256)
                    .build(),
            )
            generateKey()
        }
    }

    /** Synchronous (`commit`, not `apply`) — callers that need the write to
     * be durable before they return (e.g. a replay cursor or outbound
     * sequence number, where losing the last few ms of writes on a crash
     * would mean silently replaying or reusing an id) can rely on it. */
    fun put(name: String, value: String) {
        if (value.isEmpty()) {
            prefs.edit().remove(name).commit()
            return
        }
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.ENCRYPT_MODE, secretKey())
        val ciphertext = cipher.doFinal(value.toByteArray(Charsets.UTF_8))
        val encoded = Base64.encodeToString(cipher.iv + ciphertext, Base64.NO_WRAP)
        prefs.edit().putString(name, encoded).commit()
    }

    fun get(name: String): String {
        val encoded = prefs.getString(name, null) ?: return ""
        return runCatching {
            val packed = Base64.decode(encoded, Base64.NO_WRAP)
            require(packed.size > IV_BYTES)
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(
                Cipher.DECRYPT_MODE,
                secretKey(),
                GCMParameterSpec(128, packed.copyOfRange(0, IV_BYTES)),
            )
            String(cipher.doFinal(packed.copyOfRange(IV_BYTES, packed.size)), Charsets.UTF_8)
        }.getOrElse {
            // Ciphertext from another installation/backup must not become an
            // authentication oracle or crash loop. Require pairing again.
            prefs.edit().remove(name).commit()
            ""
        }
    }

    companion object {
        private const val KEYSTORE = "AndroidKeyStore"
        private const val TRANSFORMATION = "AES/GCM/NoPadding"
        private const val IV_BYTES = 12
    }
}
