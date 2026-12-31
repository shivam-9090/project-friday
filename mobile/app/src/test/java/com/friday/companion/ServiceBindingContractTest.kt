package com.friday.companion

import java.io.File
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Framework contracts that cannot be unit-tested without Robolectric, pinned
 * by inspecting the source instead. Both bugs below were live in the shipped
 * APK and neither is visible to the compiler or to lint.
 *
 * 1. `bindService(intent, connection, 0)` — flags of ZERO. With flags=0 the
 *    bind only succeeds if the service is ALREADY running, so on a cold start
 *    (or racing the startForegroundService that precedes it) bindService
 *    returned false, `service` stayed null, and every control on the screen
 *    became a silent no-op. Worse, Android registers the ServiceConnection
 *    even when bindService returns false, so the `bound = bindService(...)`
 *    idiom also leaked it ("Activity has leaked ServiceConnection").
 *
 * 2. `startForeground(id, notification)` as the catch-branch fallback. The
 *    2-arg overload falls back to the MANIFEST's declared foregroundServiceType,
 *    which here is `dataSync|microphone`. So when the 3-arg call failed because
 *    RECORD_AUDIO was not granted, the fallback threw the same SecurityException
 *    again — uncaught, killing the service on startup.
 */
class ServiceBindingContractTest {

    private fun source(name: String): String {
        val f = File("src/main/java/com/friday/companion/$name")
        assertTrue("cannot find $name (working dir: ${File(".").absolutePath})", f.exists())
        return f.readText()
    }

    private fun manifest(): String {
        val f = File("src/main/AndroidManifest.xml")
        assertTrue("cannot find AndroidManifest.xml", f.exists())
        return f.readText()
    }

    // ── binding ─────────────────────────────────────────────────────────────

    @Test
    fun `activities never bind with zero flags`() {
        for (name in listOf("MainActivity.kt", "TalkActivity.kt")) {
            val src = source(name)
            // Matched on the trailing argument list rather than the whole
            // call: the intent argument contains its own parentheses
            // (`Intent(this, FridayService::class.java)`), which a naive
            // `bindService\([^)]*,\s*0\s*\)` cannot span — it silently matched
            // nothing and the test passed against the very code it was
            // written to reject.
            assertFalse(
                "$name binds with flags=0 — that only connects to an ALREADY running " +
                    "service, so a cold start silently never binds",
                Regex(""",\s*connection\s*,\s*0\s*\)""").containsMatchIn(src),
            )
        }
    }

    @Test
    fun `activities bind with BIND_AUTO_CREATE`() {
        for (name in listOf("MainActivity.kt", "TalkActivity.kt")) {
            assertTrue(
                "$name must bind with BIND_AUTO_CREATE so the service is created on demand",
                source(name).contains("BIND_AUTO_CREATE"),
            )
        }
    }

    @Test
    fun `a failed bind still releases the registered connection`() {
        // Android registers the ServiceConnection even when bindService()
        // returns false, so the failure path must unbind or it leaks.
        for (name in listOf("MainActivity.kt", "TalkActivity.kt")) {
            val src = source(name)
            assertTrue(
                "$name must unbind on a failed bind — the connection is registered regardless",
                src.contains("unbindService(connection)"),
            )
            assertFalse(
                "$name still assigns bound directly from bindService()'s return value, " +
                    "which loses the connection registered on a false return",
                Regex("""bound\s*=\s*bindService\(""").containsMatchIn(src),
            )
        }
    }

    // ── foreground service ──────────────────────────────────────────────────

    @Test
    fun `startForeground fallback never uses the manifest declared types`() {
        val src = source("FridayService.kt")
        assertFalse(
            "the 2-arg startForeground falls back to the manifest's " +
                "dataSync|microphone types and rethrows the same SecurityException",
            Regex("""catch[^{]*\{\s*startForeground\(\s*\d+\s*,\s*\w+\s*\)""")
                .containsMatchIn(src),
        )
        assertTrue(
            "the fallback must request only the permission-free dataSync type",
            src.contains("FOREGROUND_SERVICE_TYPE_DATA_SYNC"),
        )
    }

    @Test
    fun `every declared foreground service type has its permission`() {
        val m = manifest()
        if (m.contains("microphone")) {
            assertTrue(
                "foregroundServiceType includes microphone without FOREGROUND_SERVICE_MICROPHONE",
                m.contains("android.permission.FOREGROUND_SERVICE_MICROPHONE"),
            )
        }
        if (m.contains("dataSync")) {
            assertTrue(
                "foregroundServiceType includes dataSync without FOREGROUND_SERVICE_DATA_SYNC",
                m.contains("android.permission.FOREGROUND_SERVICE_DATA_SYNC"),
            )
        }
    }

    @Test
    fun `telephony permissions do not silently hide the app from tablets`() {
        val m = manifest()
        if (m.contains("android.permission.CALL_PHONE") ||
            m.contains("android.permission.SEND_SMS")
        ) {
            assertTrue(
                "CALL_PHONE/SEND_SMS imply required telephony hardware, which removes " +
                    "the app from tablets and ChromeOS unless declared not-required",
                Regex("""uses-feature[^>]*android\.hardware\.telephony[^>]*required="false"""")
                    .containsMatchIn(m),
            )
        }
    }

    // ── identity/storage keys must survive a rename ─────────────────────────

    @Test
    fun `storage identifiers keep their historical prefix`() {
        // These are Keystore aliases and SharedPreferences file names, not
        // display names. Renaming them orphans the non-exportable device key
        // and every stored session, forcing a full re-pair on upgrade.
        assertTrue(
            "the Keystore alias changed — every paired device would be forced to re-pair",
            source("DeviceIdentity.kt").contains("\"baymax.mobile.device_identity.v1\""),
        )
        assertTrue(
            source("SecureCredentialStore.kt").contains("\"baymax.mobile.credentials.v1\""),
        )
        assertTrue(
            source("SessionStore.kt").contains("\"baymax_session\""),
        )
    }

    // ── the rename actually reached the UI ──────────────────────────────────

    @Test
    fun `no old assistant name is left in user-visible mobile strings`() {
        val dir = File("src/main/java/com/friday/companion")
        val offenders = dir.listFiles { f -> f.name.endsWith(".kt") }
            .orEmpty()
            .filter { it.readText().contains("BAYMAX") }
            .map { it.name }
        assertTrue("old assistant name still shown to the user in: $offenders", offenders.isEmpty())

        val strings = File("src/main/res/values/strings.xml").readText()
        assertTrue("app_name still uses the old name", strings.contains("FRIDAY"))
    }

    @Test
    fun `the mobile wake word default matches the desktop`() {
        assertTrue(
            "Prefs must default to the same wake word as backend/config.yaml",
            source("Prefs.kt").contains("\"wake_word\", \"friday\""),
        )
    }
}
