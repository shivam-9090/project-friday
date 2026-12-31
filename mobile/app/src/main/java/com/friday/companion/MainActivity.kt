package com.friday.companion

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.provider.Settings
import android.text.method.ScrollingMovementMethod
import android.transition.AutoTransition
import android.transition.TransitionManager
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updateLayoutParams
import androidx.core.view.updatePadding
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.google.android.material.materialswitch.MaterialSwitch
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.IOException

/** Sphere-first control surface for FRIDAY's persistent voice presence. */
class MainActivity : AppCompatActivity() {
    private lateinit var prefs: Prefs
    private val identity = DeviceIdentity()
    private lateinit var sphere: FridaySphereView
    private lateinit var stateText: TextView
    private lateinit var caption: TextView
    // True while the caption holds a general tip. A tip may be replaced by the
    // next tip; something FRIDAY or the user said may not, or a typed question
    // would lose its answer the moment the voice state changes.
    private var captionIsTip = true
    private lateinit var routeText: TextView
    private lateinit var statusText: TextView
    private lateinit var statusDot: View
    private lateinit var convSwitch: MaterialSwitch
    private lateinit var bluetoothSwitch: MaterialSwitch
    private lateinit var input: EditText
    private val ui = Handler(Looper.getMainLooper())

    // Bound-service link to FridayService (mobile/IMPLEMENTATION_TRACKER.md
    // M0) — replaces reaching into the static `FridayService.instance` and
    // registering onto its single-slot `chatListener`, which silently
    // dropped whichever Activity's callback wasn't the most recent one to
    // resume. `events` is a multicast SharedFlow, so binding/collecting here
    // never steps on another bound Activity (e.g. TalkActivity) doing the
    // same thing concurrently.
    private var service: FridayService? = null
    private var bound = false
    private var eventsJob: Job? = null
    private var pendingServiceAction: ((FridayService) -> Unit)? = null
    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            service = (binder as? FridayService.LocalBinder)?.getService()
            observeServiceEvents()
            service?.let { connected ->
                pendingServiceAction?.also { it(connected) }
                pendingServiceAction = null
            }
        }
        override fun onServiceDisconnected(name: ComponentName?) {
            service = null
        }
    }

    private fun bindToService() {
        if (bound) return
        // BIND_AUTO_CREATE, not 0. With flags=0 the bind only succeeds if the
        // service is ALREADY running, so on a normal cold start (or racing the
        // startForegroundService that precedes it) bindService returned false,
        // `service` stayed null, and every control on this screen became a
        // silent no-op — the app looked alive but did nothing.
        //
        // Ownership starts at the CALL, not at the return value: Android
        // registers the ServiceConnection even when bindService() returns
        // false, and it must still be unbound or it leaks ("Activity has
        // leaked ServiceConnection"). onStop only unbinds when `bound`, so
        // set it first and undo it on failure.
        bound = true
        if (!bindService(Intent(this, FridayService::class.java), connection,
                         Context.BIND_AUTO_CREATE)) {
            runCatching { unbindService(connection) }
            bound = false
        }
    }

    private fun observeServiceEvents() {
        eventsJob?.cancel()
        val svc = service ?: return
        eventsJob = lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                svc.events.collect { (kind, value) -> handleServiceEvent(kind, value) }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_main)
        prefs = Prefs(this)

        sphere = findViewById(R.id.livingSphere)
        stateText = findViewById(R.id.homeState)
        caption = findViewById(R.id.homeCaption)
        caption.movementMethod = ScrollingMovementMethod()      // long answers scroll
        routeText = findViewById(R.id.routeText)
        statusText = findViewById(R.id.statusText)
        statusDot = findViewById(R.id.statusDot)
        input = findViewById(R.id.input)
        convSwitch = findViewById(R.id.convSwitch)
        bluetoothSwitch = findViewById(R.id.bluetoothSwitch)

        requestVoicePermissions()

        val root = findViewById<FrameLayout>(R.id.root)
        keepClearOfSystemBars(findViewById(R.id.content))
        val settingsPanel = findViewById<View>(R.id.settingsPanel)
        keepClearOfSystemBars(settingsPanel, moveInstead = true)
        findViewById<ImageButton>(R.id.settingsBtn).setOnClickListener {
            TransitionManager.beginDelayedTransition(root, AutoTransition().apply { duration = 220 })
            settingsPanel.visibility = if (settingsPanel.visibility == View.GONE) View.VISIBLE else View.GONE
        }

        val host = findViewById<EditText>(R.id.host).apply { setText(prefs.host) }
        val port = findViewById<EditText>(R.id.port).apply { setText(prefs.port) }
        val pairingCode = findViewById<EditText>(R.id.pairingCode)

        bluetoothSwitch.isChecked = prefs.bluetoothOnly
        bluetoothSwitch.setOnCheckedChangeListener { _, enabled ->
            prefs.bluetoothOnly = enabled
            service?.setBluetoothOnly(enabled)
            if (enabled && !FridayService.bluetoothReady) showVoiceState("waiting_bluetooth")
        }

        convSwitch.isChecked = prefs.conversational
        convSwitch.setOnCheckedChangeListener { _, enabled ->
            prefs.conversational = enabled
            if (enabled) ensureVoiceReady {
                startFriday()
                service?.setConversational(true)
                showVoiceState(if (prefs.bluetoothOnly && !FridayService.bluetoothReady) "waiting_bluetooth" else "armed")
            } else {
                service?.setConversational(false)
                showVoiceState("offline")
            }
        }

        sphere.setOnClickListener {
            ensureVoiceReady {
                withFridayService { connected ->
                    if (!prefs.conversational) {
                        prefs.conversational = true
                        convSwitch.isChecked = true
                    } else connected.talk()
                }
            }
        }
        sphere.setOnLongClickListener {
            prefs.conversational = !prefs.conversational
            convSwitch.isChecked = prefs.conversational
            true
        }

        findViewById<ImageButton>(R.id.mic).setOnClickListener {
            ensureVoiceReady {
                withFridayService { it.talk() }
            }
        }

        findViewById<FrameLayout>(R.id.send).setOnClickListener { sendMessage() }
        input.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_SEND) { sendMessage(); true } else false
        }

        findViewById<Button>(R.id.connect).setOnClickListener {
            prefs.host = host.text.toString().trim()
            prefs.port = port.text.toString().trim()
            ensureVoiceReady { startFriday() }
            settingsPanel.visibility = View.GONE
        }
        findViewById<Button>(R.id.stop).setOnClickListener {
            prefs.conversational = false
            convSwitch.isChecked = false
            // Unbind first — a service stays alive past stopService() while
            // any client is still bound to it.
            eventsJob?.cancel()
            eventsJob = null
            if (bound) {
                unbindService(connection)
                bound = false
            }
            service = null
            stopService(Intent(this, FridayService::class.java))
            showVoiceState("offline")
        }
        findViewById<Button>(R.id.pairBtn).setOnClickListener {
            val h = host.text.toString().trim()
            val po = port.text.toString().trim()
            val code = pairingCode.text.toString().trim()
            if (h.isBlank() || po.isBlank() || code.isBlank()) {
                toast("Enter the PC address, port and pairing code")
            } else runCatching { GatewayEndpoint(h, po.toInt()) }
                .onSuccess {
                    prefs.host = h
                    prefs.port = po
                    doPair(it, code)
                }
                .onFailure { toast("Enter a valid HTTPS gateway address and port") }
        }

        findViewById<Button>(R.id.permUsage).setOnClickListener {
            startActivity(Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS))
        }
        findViewById<Button>(R.id.permNotif).setOnClickListener {
            startActivity(Intent("android.settings.ACTION_NOTIFICATION_LISTENER_SETTINGS"))
        }
        findViewById<Button>(R.id.permAssist).setOnClickListener {
            try {
                startActivity(Intent("android.settings.VOICE_INPUT_SETTINGS"))
            } catch (_: Exception) {
                startActivity(Intent(Settings.ACTION_MANAGE_DEFAULT_APPS_SETTINGS))
            }
        }
        findViewById<MaterialSwitch>(R.id.floatSwitch).setOnCheckedChangeListener { button, enabled ->
            if (!enabled) stopService(Intent(this, BubbleService::class.java))
            else if (Settings.canDrawOverlays(this)) startService(Intent(this, BubbleService::class.java))
            else {
                button.isChecked = false
                startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
            }
        }

        if (prefs.conversational && hasVoicePermissions() && prefs.token.isNotBlank()) startFriday()
        showVoiceState(when {
            prefs.token.isBlank() -> "offline"
            prefs.conversational && prefs.bluetoothOnly && !FridayService.bluetoothReady -> "waiting_bluetooth"
            prefs.conversational -> "armed"
            else -> "offline"
        })
        // statusPoll itself starts from onStart() (called right after this),
        // tied to the same started/stopped lifecycle as the service binding.
    }

    /** Adds the status bar, navigation bar and keyboard to the padding (or margin)
     * from the layout. fitsSystemWindows would replace that padding instead, which
     * left every card touching the edge of the screen. */
    private fun keepClearOfSystemBars(view: View, moveInstead: Boolean = false) {
        val margins = view.layoutParams as ViewGroup.MarginLayoutParams
        val top = if (moveInstead) margins.topMargin else view.paddingTop
        val bottom = if (moveInstead) margins.bottomMargin else view.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(view) { v, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout() or
                    WindowInsetsCompat.Type.ime(),
            )
            if (moveInstead) v.updateLayoutParams<ViewGroup.MarginLayoutParams> {
                topMargin = top + bars.top
                bottomMargin = bottom + bars.bottom
            } else v.updatePadding(top = top + bars.top, bottom = bottom + bars.bottom)
            insets
        }
    }

    override fun onStart() {
        super.onStart()
        bindToService()
        ui.post(statusPoll)
    }

    override fun onStop() {
        ui.removeCallbacks(statusPoll)
        eventsJob?.cancel()
        eventsJob = null
        if (bound) {
            unbindService(connection)
            bound = false
        }
        service = null
        super.onStop()
    }

    private fun handleServiceEvent(kind: String, value: String) {
        when (kind) {
            "vstate" -> showVoiceState(value)
            "level" -> sphere.setAudioLevel(value.toFloatOrNull() ?: 0f)
            "route" -> routeText.text = value
            "partial" -> showWords(value)
            "heard" -> {
                showWords(value)
                showVoiceState("thinking")
            }
            "reply" -> {
                showWords(value)
                showVoiceState("speaking")
            }
            "state" -> if (value == "thinking") showVoiceState("thinking")
            "connection" -> when (value) {
                "online" -> {
                    captionIsTip = true      // the "not answering" message is no longer true
                    showVoiceState(if (prefs.conversational) "armed" else "offline")
                }
                "pairing_required" -> {
                    showWords("Pair with your PC first: tap the sliders at the top.")
                    showVoiceState("offline")
                }
                "offline" -> {
                    showWords("Your PC is not answering. Is FRIDAY running? Trying again…")
                    showVoiceState("offline")
                }
            }
            "failure" -> {
                showWords(value)
                showVoiceState("failed")
            }
        }
    }

    private fun showVoiceState(state: String) {
        val sphereState: String
        val label: String
        val hint: String
        when (state) {
            "waiting_bluetooth" -> {
                sphereState = "offline"; label = "CONNECT EARBUDS"
                hint = "FRIDAY listens only when a Bluetooth microphone is connected."
            }
            "armed", "waiting" -> {
                sphereState = "armed"; label = "READY · SAY “FRIDAY”"
                hint = "Your earbuds are the private doorway to FRIDAY."
            }
            "wake_detected", "listening" -> {
                sphereState = "listening"; label = "LISTENING"
                hint = "Go ahead."
            }
            "thinking" -> {
                sphereState = "thinking"; label = "THINKING"
                hint = "Working with your PC."
            }
            "speaking" -> {
                sphereState = "speaking"; label = "SPEAKING"
                hint = caption.text.toString().ifBlank { "FRIDAY is responding." }
            }
            "failed" -> {
                sphereState = "offline"; label = "TURN FAILED"
                hint = caption.text.toString().ifBlank { "The turn did not complete." }
            }
            else -> {
                sphereState = "offline"; label = "FRIDAY PAUSED"
                hint = if (prefs.token.isBlank()) "Pair with your PC first: tap the sliders at the top."
                    else "Tap the sphere to bring FRIDAY back."
            }
        }
        sphere.setState(sphereState)
        stateText.text = label
        if (caption.text.isBlank() || captionIsTip) {
            caption.text = hint
            captionIsTip = true
        }
    }

    private fun showWords(text: String) {
        caption.text = text
        caption.scrollTo(0, 0)
        captionIsTip = false
    }

    private fun sendMessage() {
        val text = input.text.toString().trim()
        if (text.isEmpty()) return
        withFridayService { connected ->
            if (connected.sendChat(text)) {
                showWords(text)
                input.setText("")
                showVoiceState("thinking")
            } else toast("FRIDAY is connecting; your message was not sent")
        }
    }

    private fun withFridayService(action: (FridayService) -> Unit) {
        val connected = service
        if (connected != null) action(connected)
        else {
            pendingServiceAction = action
            startFriday()
            statusText.text = "CONNECTING · ${prefs.host}"
        }
    }

    private fun startFriday() {
        if (!hasVoicePermissions()) return
        val intent = Intent(this, FridayService::class.java)
        if (Build.VERSION.SDK_INT >= 26) startForegroundService(intent) else startService(intent)
        bindToService()
    }

    private fun voicePermissions(): Array<String> {
        val result = mutableListOf(Manifest.permission.RECORD_AUDIO)
        if (Build.VERSION.SDK_INT >= 31) result += Manifest.permission.BLUETOOTH_CONNECT
        if (Build.VERSION.SDK_INT >= 33) result += Manifest.permission.POST_NOTIFICATIONS
        return result.toTypedArray()
    }

    private fun hasVoicePermissions() =
        voicePermissions().all { checkSelfPermission(it) == PackageManager.PERMISSION_GRANTED }

    private fun requestVoicePermissions() {
        val missing = voicePermissions().filter {
            checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isNotEmpty()) requestPermissions(missing.toTypedArray(), 20)
    }

    private fun ensureVoiceReady(action: () -> Unit) {
        if (hasVoicePermissions()) action()
        else {
            requestVoicePermissions()
            toast("Allow microphone and nearby-device access, then tap again")
        }
    }

    private fun doPair(endpoint: GatewayEndpoint, code: String) {
        val client = OkHttpClient()
        // Generate (or reuse) the non-exportable Keystore keypair BEFORE
        // pairing and send only the public half — the private key never
        // leaves the device, so there is no shared secret for the server
        // to store, transmit, or leak. See DeviceIdentity / M0.
        val publicKeyPem = runCatching { identity.publicKeyPem() }.getOrElse {
            return toastOnUi("Could not create a device identity: ${it.message}")
        }
        val json = JSONObject()
            .put("code", code)
            .put("device_name", Build.MODEL ?: "Android")
            .put("public_key", publicKeyPem)
        val body = json.toString().toRequestBody("application/json; charset=utf-8".toMediaTypeOrNull())
        val request = Request.Builder().url(endpoint.https("device/pair")).post(body).build()
        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) = toastOnUi("Pairing failed: ${e.message}")
            override fun onResponse(call: Call, response: Response) {
                val raw = response.body?.string().orEmpty()
                if (!response.isSuccessful) return toastOnUi("Pairing code was not accepted")
                runCatching {
                    val data = JSONObject(raw)
                    prefs.deviceId = data.getString("device_id")
                    authenticate(client, endpoint)
                }.onFailure { toastOnUi("Unexpected pairing response") }
            }
        })
    }

    private fun authenticate(client: OkHttpClient, endpoint: GatewayEndpoint) {
        // Step 1: request a fresh, single-use nonce for this device.
        val challengeReq = JSONObject().put("device_id", prefs.deviceId)
        val challengeBody = challengeReq.toString()
            .toRequestBody("application/json; charset=utf-8".toMediaTypeOrNull())
        val challengeRequest = Request.Builder()
            .url(endpoint.https("device/challenge")).post(challengeBody).build()
        client.newCall(challengeRequest).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) = toastOnUi("Authentication failed: ${e.message}")
            override fun onResponse(call: Call, response: Response) {
                val raw = response.body?.string().orEmpty()
                if (!response.isSuccessful) return toastOnUi("Authentication was rejected")
                val challengeId = runCatching { JSONObject(raw).getString("challenge_id") }
                    .getOrElse { return toastOnUi("Unexpected challenge response") }
                val nonce = runCatching { JSONObject(raw).getString("nonce") }
                    .getOrElse { return toastOnUi("Unexpected challenge response") }
                // Step 2: sign the nonce with the Keystore private key — this
                // IS the proof of possession, standing in for the old
                // shared device_key.
                val signature = runCatching { identity.sign(nonce) }
                    .getOrElse { return toastOnUi("Could not sign the auth challenge: ${it.message}") }
                submitSignedChallenge(client, endpoint, challengeId, signature)
            }
        })
    }

    private fun submitSignedChallenge(
        client: OkHttpClient,
        endpoint: GatewayEndpoint,
        challengeId: String,
        signature: String,
    ) {
        val json = JSONObject()
            .put("device_id", prefs.deviceId)
            .put("challenge_id", challengeId)
            .put("signature", signature)
        val body = json.toString().toRequestBody("application/json; charset=utf-8".toMediaTypeOrNull())
        val request = Request.Builder().url(endpoint.https("device/auth")).post(body).build()
        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) = toastOnUi("Authentication failed: ${e.message}")
            override fun onResponse(call: Call, response: Response) {
                val raw = response.body?.string().orEmpty()
                if (!response.isSuccessful) return toastOnUi("Authentication was rejected")
                runCatching {
                    val data = JSONObject(raw)
                    prefs.token = data.getString("access_token")
                    prefs.refreshToken = data.getString("refresh_token")
                    runOnUiThread {
                        toast("Phone paired with FRIDAY")
                        if (hasVoicePermissions()) startFriday()
                    }
                }.onFailure { toastOnUi("Unexpected authentication response") }
            }
        })
    }

    private fun toast(message: String) =
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()

    private fun toastOnUi(message: String) = runOnUiThread { toast(message) }

    private val statusPoll = object : Runnable {
        override fun run() {
            if (service == null) bindToService()
            when {
                prefs.token.isBlank() -> {
                    statusText.text = "NOT PAIRED"
                    statusDot.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(this@MainActivity, R.color.bad))
                }
                FridayService.connected -> {
                    statusText.text = "PC ONLINE · ${prefs.host}"
                    statusDot.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(this@MainActivity, R.color.ok))
                }
                service != null -> {
                    statusText.text = "CONNECTING · ${prefs.host}"
                    statusDot.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(this@MainActivity, R.color.warning))
                }
                else -> {
                    statusText.text = "OFFLINE"
                    statusDot.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(this@MainActivity, R.color.bad))
                }
            }
            routeText.text = if (FridayService.bluetoothReady) FridayService.audioRoute
                else if (prefs.bluetoothOnly) "Bluetooth microphone required" else "Phone microphone enabled"
            ui.postDelayed(this, 1000)
        }
    }

    override fun onDestroy() {
        ui.removeCallbacks(statusPoll)
        super.onDestroy()
    }
}
