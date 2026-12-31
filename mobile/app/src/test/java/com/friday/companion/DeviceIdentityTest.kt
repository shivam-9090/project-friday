package com.friday.companion

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Base64

/** Only [DeviceIdentity.wrapPem] is testable here without Robolectric —
 * real Keystore key generation/signing needs an actual Android security
 * provider. This confirms the one pure, extractable piece is correct: a
 * Python `cryptography.hazmat` server (see
 * tests/test_device_asymmetric_identity.py) must be able to parse
 * whatever this produces. */
class DeviceIdentityTest {

    @Test
    fun `wraps DER bytes with standard PEM public key headers`() {
        val der = byteArrayOf(1, 2, 3, 4, 5)
        val pem = DeviceIdentity.wrapPem(der)
        assertTrue(pem.startsWith("-----BEGIN PUBLIC KEY-----\n"))
        assertTrue(pem.endsWith("-----END PUBLIC KEY-----\n"))
    }

    @Test
    fun `the base64 body round-trips back to the exact original bytes`() {
        val der = ByteArray(97) { (it * 7 % 251).toByte() }  // arbitrary, not aligned to 64/3
        val pem = DeviceIdentity.wrapPem(der)

        val body = pem
            .removePrefix("-----BEGIN PUBLIC KEY-----\n")
            .removeSuffix("-----END PUBLIC KEY-----\n")
            .replace("\n", "")
        val decoded = Base64.getDecoder().decode(body)

        assertEquals(der.toList(), decoded.toList())
    }

    @Test
    fun `wraps base64 body at 64 characters per line, per RFC 7468`() {
        val der = ByteArray(200) { it.toByte() }  // long enough to need several lines
        val pem = DeviceIdentity.wrapPem(der)
        val bodyLines = pem
            .removePrefix("-----BEGIN PUBLIC KEY-----\n")
            .removeSuffix("\n-----END PUBLIC KEY-----\n")
            .split("\n")

        for (line in bodyLines.dropLast(1)) {  // every line except a possibly-short last one
            assertEquals(64, line.length)
        }
        assertTrue(bodyLines.last().length <= 64)
    }

    @Test
    fun `handles empty input without crashing`() {
        val pem = DeviceIdentity.wrapPem(ByteArray(0))
        assertEquals("-----BEGIN PUBLIC KEY-----\n\n-----END PUBLIC KEY-----\n", pem)
    }
}
