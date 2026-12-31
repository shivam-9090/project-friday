package com.friday.companion

import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import java.security.KeyPairGenerator
import java.security.KeyStore
import java.security.PrivateKey
import java.security.Signature
import java.security.spec.ECGenParameterSpec
import java.util.Base64

/**
 * Non-exportable Keystore-resident EC (P-256) device identity — the
 * asymmetric replacement for the shared `device_key` secret
 * (mobile/IMPLEMENTATION_TRACKER.md M0). The private key never leaves the
 * device (StrongBox/TEE-backed where the hardware supports it, and simply
 * non-exportable software Keystore otherwise); only the public key is ever
 * sent to the server (`POST /device/pair`'s `public_key` field), and
 * proof-of-possession happens per auth by signing a fresh single-use nonce
 * the server hands out via `POST /device/challenge` — see
 * `friday_core.security.verify_device_signature` for the matching
 * server-side verification.
 *
 * Deliberately uses `java.util.Base64` rather than `android.util.Base64`
 * for the parts that don't strictly need the Android framework (both are
 * available on minSdk 26+) — it means [wrapPem] is a pure function, usable
 * from a plain JVM unit test without Robolectric, unlike the actual
 * Keystore key generation/signing below it.
 */
class DeviceIdentity {
    private fun keyStore(): KeyStore = KeyStore.getInstance(KEYSTORE).apply { load(null) }

    /** Generates the keypair on first use; a no-op if Keystore already
     * holds one under [KEY_ALIAS] from a prior pairing. */
    fun ensureKeyPair() {
        val ks = keyStore()
        if (ks.containsAlias(KEY_ALIAS)) return
        val generator = KeyPairGenerator.getInstance(KeyProperties.KEY_ALGORITHM_EC, KEYSTORE)
        generator.initialize(
            KeyGenParameterSpec.Builder(KEY_ALIAS, KeyProperties.PURPOSE_SIGN)
                .setDigests(KeyProperties.DIGEST_SHA256)
                .setAlgorithmParameterSpec(ECGenParameterSpec("secp256r1"))
                .build(),
        )
        generator.generateKeyPair()
    }

    /** PEM-encoded (SubjectPublicKeyInfo) public key to send during
     * pairing — the only half of the keypair that ever leaves the device. */
    fun publicKeyPem(): String {
        ensureKeyPair()
        val der = keyStore().getCertificate(KEY_ALIAS).publicKey.encoded
        return wrapPem(der)
    }

    /** Signs [nonce]'s exact UTF-8 bytes with the Keystore private key.
     * Returns a base64 DER-encoded ECDSA signature — send this plus the
     * matching challenge_id to `/device/auth`. */
    fun sign(nonce: String): String {
        ensureKeyPair()
        val privateKey = keyStore().getKey(KEY_ALIAS, null) as PrivateKey
        val bytes = Signature.getInstance("SHA256withECDSA").apply {
            initSign(privateKey)
            update(nonce.toByteArray(Charsets.UTF_8))
        }.sign()
        return Base64.getEncoder().encodeToString(bytes)
    }

    fun hasIdentity(): Boolean = keyStore().containsAlias(KEY_ALIAS)

    companion object {
        private const val KEYSTORE = "AndroidKeyStore"
        // NOTE: keeps the historical "baymax." prefix on purpose. This is a
        // Keystore alias, not a display name — renaming it would orphan the
        // non-exportable private key already on every paired device and force
        // a full re-pair. Same reasoning for the SharedPreferences names in
        // SessionStore / SecureCredentialStore.
        private const val KEY_ALIAS = "baymax.mobile.device_identity.v1"

        /** Wraps raw X.509 SubjectPublicKeyInfo DER bytes as PEM, 64-char
         * lines per RFC 7468. Pure — no Keystore dependency. */
        fun wrapPem(derBytes: ByteArray): String {
            val encoded = Base64.getEncoder().encodeToString(derBytes)
            val body = encoded.chunked(64).joinToString("\n")
            return "-----BEGIN PUBLIC KEY-----\n$body\n-----END PUBLIC KEY-----\n"
        }
    }
}
