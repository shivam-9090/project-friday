package com.friday.companion

import android.Manifest
import android.app.*
import android.app.usage.UsageStatsManager
import android.content.*
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.*
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit

class FridayService : Service() {
    companion object {
        const val CH = "friday_link"
        // Read-only ambient status, safe as a bare static: not a callback
        // registration, so there's nothing to leak or silently overwrite.
        var instance: FridayService? = null
        var connected = false
        var audioRoute = "No earbuds"
        var bluetoothReady = false
        val pendingNotifications = ArrayDeque<JSONObject>()
    }

    /** Bind target for UI callers (mobile/IMPLEMENTATION_TRACKER.md M0) —
     * replaces the old single-slot static `chatListener`, which silently
     * dropped one Activity's callback whenever another Activity became
     * resumed and overwrote it. [events] is a hot, multicast flow: any
     * number of bound Activities can collect it concurrently without
     * stepping on each other. */
    inner class LocalBinder : Binder() {
        fun getService(): FridayService = this@FridayService
    }
    private val binder = LocalBinder()
    private val _events = MutableSharedFlow<Pair<String, String>>(extraBufferCapacity = 64)
    val events: SharedFlow<Pair<String, String>> = _events

    private val client = OkHttpClient.Builder().pingInterval(20, TimeUnit.SECONDS)
        .retryOnConnectionFailure(true).build()
    private var ws: WebSocket? = null
    private val handler = Handler(Looper.getMainLooper())
    private var running = false
    private lateinit var audioRouteController: BluetoothAudioController
    private lateinit var sessions: SessionStore
    private lateinit var media: RealtimeMediaClient
    private lateinit var controller: VoiceSessionController
    private var pendingVoiceTurnId: String? = null
    private var replyTimeout: Runnable? = null
    private var idleTimeoutRunnable: Runnable? = null
    // Android constructs a Service before Service.attach() installs its base
    // Context. ApprovalManager -> Prefs -> getSharedPreferences() needs that
    // Context, so creating it as a field initializer crashes the service before
    // onCreate(). Initialise every Context-owning dependency from onCreate().
    private lateinit var approvals: ApprovalManager
    private val notifiedApprovalIds = mutableSetOf<String>()
    private val identity = DeviceIdentity()
    val voice = VoiceManager(this)
    @JvmField var conversational = false

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onCreate() {
        super.onCreate()
        instance = this
        approvals = ApprovalManager(applicationContext)
        sessions = SessionStore(this)
        media = RealtimeMediaClient(this, client, sessions)

        // The sole session/microphone owner (mobile/IMPLEMENTATION_TRACKER.md
        // M1). It decides central-media-vs-local via the callbacks below;
        // voice.setCentralMediaActive(...) below is a SEPARATE, still-needed
        // low-level mutex inside VoiceManager itself (it's what actually
        // stops the local SpeechRecognizer from competing for the mic while
        // LiveKit has it) — this controller layers a real, testable state
        // machine on top of that, it doesn't replace it.
        controller = VoiceSessionController(
            useCentralMedia = { true },   // central/LiveKit is always attempted first, matching prior behavior
            startMedia = { startRealtimeVoice() },
            stopMedia = { media.stop() },
            startLocalListening = { voice.startListening() },
            stopLocalListening = { voice.setCentralMediaActive(false); voice.stopListening() },
            speakLocally = { text -> voice.speak(text) },
            cutAssistantAudio = { voice.interrupt() },
            // "Go back to sleep" (wake word required again) after 5 minutes
            // of armed silence — nobody talking, no turn in flight. Chosen
            // to comfortably outlast a normal pause in conversation while
            // still not keeping the mic hot indefinitely if the user walked
            // away. IMPLEMENTATION_TRACKER.md M1 "session timeout".
            idleTimeoutMs = 5 * 60_000L,
            scheduleIdleTimeout = { delay, action ->
                idleTimeoutRunnable?.let(handler::removeCallbacks)
                val r = Runnable(action)
                idleTimeoutRunnable = r
                handler.postDelayed(r, delay)
            },
            cancelIdleTimeout = {
                idleTimeoutRunnable?.let(handler::removeCallbacks)
                idleTimeoutRunnable = null
            },
        )
        controller.onStateChanged = { _, to -> handler.post {
            val name = to.name.lowercase()
            BubbleService.setState(name)
            emit("vstate", name)
            updateNotification()
        } }

        media.onState = { state, detail -> handler.post {
            when (state) {
                RealtimeMediaClient.State.CONNECTING -> {
                    voice.setCentralMediaActive(true)
                    controller.onMediaConnecting()
                }
                RealtimeMediaClient.State.LISTENING -> {
                    voice.setCentralMediaActive(true)
                    controller.onMediaListening()
                }
                RealtimeMediaClient.State.FAILED -> {
                    voice.setCentralMediaActive(false)
                    controller.onMediaFailed()
                    emit("failure", detail ?: "Realtime voice session failed")
                }
                RealtimeMediaClient.State.IDLE -> voice.setCentralMediaActive(false)
            }
            updateNotification()
        } }
        audioRouteController = BluetoothAudioController(this)
        audioRouteController.onState = { route ->
            bluetoothReady = route.connected
            audioRoute = route.name
            voice.onAudioGateChanged(!Prefs(this).bluetoothOnly || route.connected)
            if (Prefs(this).bluetoothOnly && !route.connected) media.stop()
            else if (conversational) startRealtimeVoice()
            emit("route", if (route.connected) route.name else "No Bluetooth microphone")
            updateNotification()
        }
        audioRouteController.start()

        voice.canUseMicrophone = {
            val p = Prefs(this)
            !p.bluetoothOnly || audioRouteController.isReady()
        }
        voice.wakeWord = Prefs(this).wakeWord
        voice.requireWakeWord = true
        voice.init()
        voice.onCommand = { sendChatVoice(it) }
        voice.onState = {
            // Local-only states (e.g. "waiting_bluetooth", "unavailable")
            // that don't map onto the fsm still reach the UI directly here;
            // controller.onStateChanged above is the authoritative source
            // for the states it owns and may emit a second, more precise
            // update for the same moment — both are harmless to the UI.
            BubbleService.setState(it)
            emit("vstate", it)
            updateNotification()
        }
        voice.onSpeechStarted = { controller.onUserSpeechDetected() }
        voice.onSpeechEnded = { controller.onAssistantSpeechDone() }
        voice.onPartial = { emit("partial", it) }
        voice.onHeard = { emit("heard", it); controller.onTurnCommitted() }
        voice.onLevel = { emit("level", it.toString()) }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        instance = this
        startFg()
        connect()
        if (!running) {
            running = true
            handler.post(telemetryLoop)
            handler.post(approvalPollLoop)
        }
        conversational = Prefs(this).conversational
        if (conversational && hasMic()) handler.post {
            voice.onAudioGateChanged(!Prefs(this).bluetoothOnly || audioRouteController.isReady())
            controller.start()
        }
        return START_STICKY
    }

    private fun emit(kind: String, value: String) {
        handler.post { _events.tryEmit(kind to value) }
    }

    private fun hasMic() =
        checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    private fun startFg() {
        val n = buildNotification()
        if (Build.VERSION.SDK_INT >= 29) {
            var type = ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            if (hasMic()) type = type or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            try {
                startForeground(1, n, type)
            } catch (_: Exception) {
                // Retry with ONLY the type we are certain of. The 2-arg
                // overload falls back to the manifest's declared types, which
                // include `microphone` — so if the first call failed because
                // RECORD_AUDIO isn't granted, that one throws the same
                // SecurityException again, uncaught, killing the service on
                // startup. dataSync needs no runtime permission.
                runCatching {
                    startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
                }
            }
        } else startForeground(1, n)
    }

    private fun stateText(): String = when {
        !connected -> "Connecting to FRIDAY gateway"
        Prefs(this).bluetoothOnly && !bluetoothReady -> "Waiting for Bluetooth earbuds"
        conversational -> "Realtime voice active · $audioRoute"
        else -> "Connected · microphone paused"
    }

    private fun buildNotification(): Notification {
        if (Build.VERSION.SDK_INT >= 26) {
            val channel = NotificationChannel(CH, "FRIDAY presence", NotificationManager.IMPORTANCE_LOW)
                .apply {
                    description = "Shows when FRIDAY can use the microphone and secure gateway link."
                    setShowBadge(false)
                }
            (getSystemService(NOTIFICATION_SERVICE) as NotificationManager)
                .createNotificationChannel(channel)
        }
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CH)
            .setContentTitle("FRIDAY is present").setContentText(stateText())
            .setSmallIcon(android.R.drawable.ic_btn_speak_now).setContentIntent(open)
            .setOngoing(true).setOnlyAlertOnce(true).build()
    }

    private fun updateNotification() {
        if (running) (getSystemService(NOTIFICATION_SERVICE) as NotificationManager)
            .notify(1, buildNotification())
    }

    fun talk() = setConversational(true)

    fun setConversational(on: Boolean) {
        conversational = on
        Prefs(this).conversational = on
        handler.post {
            voice.wakeWord = Prefs(this).wakeWord
            if (on) controller.start() else controller.stop()
        }
        runCatching { ws?.send(envelope("mode").put("conversational", on).toString()) }
        updateNotification()
    }

    fun setBluetoothOnly(on: Boolean) {
        Prefs(this).bluetoothOnly = on
        audioRouteController.refresh()
        voice.onAudioGateChanged(!on || audioRouteController.isReady())
        if (on && !audioRouteController.isReady()) media.stop()
        else if (conversational) startRealtimeVoice()
        updateNotification()
    }

    fun toggleConversational() = setConversational(!conversational)

    fun sendChatVoice(text: String) {
        val socket = ws
        if (socket == null) {
            handler.post {
                voice.onTurnDeliveryFailed("Not connected to the FRIDAY gateway.")
                controller.onTurnDeliveryFailed()
            }
            return
        }
        val turnId = sessions.newTurnId()
        val accepted = socket.send(
            signedChatEnvelope(turnId, text)
                .put("voice", true)
                .toString(),
        )
        if (!accepted) {
            handler.post {
                voice.onTurnDeliveryFailed("Voice turn was not accepted by the network.")
                controller.onTurnDeliveryFailed()
            }
            emit("failure", "Voice turn was not delivered")
            return
        }
        pendingVoiceTurnId = turnId
        armReplyTimeout(turnId)
    }

    private fun connect() {
        if (ws != null) return
        val p = Prefs(this)
        if (p.token.isBlank()) {
            emit("connection", "pairing_required")
            return
        }
        val url = p.gateway().websocket()
        // The token travels as a WebSocket subprotocol, never in the query
        // string — a token in the URL is written straight into the server's
        // access log (and into observer/*.log on the desktop).
        val request = Request.Builder()
            .url(url)
            .addHeader("Sec-WebSocket-Protocol", "friday-auth-${p.token}")
            .build()
        ws = client.newWebSocket(request, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                connected = true
                updateNotification()
                sendState()
                webSocket.send(envelope("mode")
                    .put("conversational", conversational).toString())
                webSocket.send(
                    envelope("catch_up")
                        .put("last_seen_id", sessions.lastSeenEventId)
                        .toString(),
                )
                emit("connection", "online")
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                runCatching {
                    val o = JSONObject(text)
                    val durableType = o.optString("event_type")
                    if (durableType.isNotEmpty()) {
                        handleDurableEvent(webSocket, o, durableType)
                    } else when (val type = o.optString("type")) {
                        "reply" -> {
                            val body = o.optString("text")
                            finishPendingVoiceTurn()
                            emit("reply", body)
                            if (o.optBoolean("speak")) {
                                handler.post { controller.onAssistantReplyWithAudio(body) }
                            } else handler.post {
                                voice.onReplyDeliveredWithoutAudio()
                                controller.onAssistantReplyWithoutAudio()
                            }
                            Unit
                        }
                        "heard" -> emit("heard", o.optString("text"))
                        "say" -> {
                            val body = o.optString("text")
                            finishPendingVoiceTurn()
                            emit("reply", body)
                            handler.post { controller.onAssistantReplyWithAudio(body) }
                        }
                        "state" -> emit("state", o.optString("value"))
                        "notify" -> notifyMessage(o.optString("text"))
                        else -> handler.post {
                            val result = PhoneActions.handle(this@FridayService, type, o)
                            val reply = JSONObject().put("type", "result").put("text", result)
                            // Echo the command's own "id" back so the server can match this
                            // reply to the specific in-flight command it's waiting on — both
                            // hub implementations track pending commands by id so more than
                            // one can be outstanding at once. Older servers that never send
                            // an id just won't get one back, which is harmless.
                            val cmdId = o.optString("id")
                            if (cmdId.isNotEmpty()) reply.put("id", cmdId)
                            webSocket.send(reply.toString())
                        }
                    }
                }
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                ws = null
                connected = false
                emit("connection", "offline")
                updateNotification()
                failPendingVoiceTurn("Connection lost before FRIDAY completed the turn.")
                val code = response?.code
                if ((code == 401 || code == 403) && Prefs(this@FridayService).refreshToken.isNotEmpty())
                    refreshTokens()
                else handler.postDelayed({ connect() }, 4000)
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                ws = null
                connected = false
                emit("connection", "offline")
                updateNotification()
                failPendingVoiceTurn("Connection closed before FRIDAY completed the turn.")
                if (running) handler.postDelayed({ connect() }, 4000)
            }
        })
    }

    private val telemetryLoop = object : Runnable {
        override fun run() {
            sendState()
            if (running) handler.postDelayed(this, 5000)
        }
    }

    // Payload-bound biometric approval for R2/R3 actions. Pending backend
    // confirmations are materialized for this paired device when it polls;
    // polling remains the reconnect-safe fallback until approval push events
    // are added to the durable event stream.
    private val approvalPollLoop = object : Runnable {
        override fun run() {
            approvals.fetchPending(
                onResult = { pending -> handler.post { notifyNewApprovals(pending) } },
                onFailure = {},
            )
            if (running) handler.postDelayed(this, 20_000)
        }
    }

    private fun notifyNewApprovals(pending: List<PendingApproval>) {
        val stillPendingIds = pending.map { it.id }.toSet()
        notifiedApprovalIds.retainAll(stillPendingIds)
        for (approval in pending) {
            if (!notifiedApprovalIds.add(approval.id)) continue
            val openIntent = Intent(this, ApprovalActivity::class.java)
                .putExtra(ApprovalActivity.EXTRA_APPROVAL_ID, approval.id)
                .putExtra(ApprovalActivity.EXTRA_TOOL_NAME, approval.toolName)
                .putExtra(ApprovalActivity.EXTRA_ARGS_JSON, approval.argumentsJson)
                .putExtra(ApprovalActivity.EXTRA_RISK_LEVEL, approval.riskLevel)
                .putExtra(ApprovalActivity.EXTRA_PAYLOAD, approval.payloadToSign)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            val pi = PendingIntent.getActivity(
                this, approval.id.hashCode(), openIntent,
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
            )
            val notification = NotificationCompat.Builder(this, CH)
                .setContentTitle("FRIDAY needs your approval")
                .setContentText("${approval.riskLevel}: ${approval.toolName}")
                .setSmallIcon(android.R.drawable.ic_dialog_info)
                .setPriority(NotificationCompat.PRIORITY_HIGH)
                .setCategory(NotificationCompat.CATEGORY_CALL)
                .setAutoCancel(true)
                .setContentIntent(pi)
                .build()
            (getSystemService(NOTIFICATION_SERVICE) as NotificationManager)
                .notify(approval.id.hashCode(), notification)
        }
    }

    private fun sendState() {
        val socket = ws ?: return
        val o = envelope("state")
        val battery = getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        o.put("battery", battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY))
        o.put("charging", battery.isCharging)
        val power = getSystemService(Context.POWER_SERVICE) as PowerManager
        o.put("current_app", currentApp()).put("screen_on", power.isInteractive)
        val arr = JSONArray()
        synchronized(pendingNotifications) {
            while (pendingNotifications.isNotEmpty()) arr.put(pendingNotifications.removeFirst())
        }
        if (arr.length() > 0) o.put("notifications", arr)
        if (!socket.send(o.toString()) && arr.length() > 0) {
            synchronized(pendingNotifications) {
                for (index in 0 until arr.length()) pendingNotifications.addLast(arr.getJSONObject(index))
            }
        }
    }

    fun sendChat(text: String): Boolean {
        val turnId = sessions.newTurnId()
        return ws?.send(signedChatEnvelope(turnId, text).toString()) == true
    }

    fun pushNotification(o: JSONObject) {
        if (ws?.send(o.toString()) == true) return
        synchronized(pendingNotifications) {
            pendingNotifications.addLast(o)
            while (pendingNotifications.size > 50) pendingNotifications.removeFirst()
        }
    }

    private fun currentApp(): String = try {
        val manager = getSystemService(Context.USAGE_STATS_SERVICE) as UsageStatsManager
        val now = System.currentTimeMillis()
        manager.queryUsageStats(UsageStatsManager.INTERVAL_DAILY, now - 60_000, now)
            ?.maxByOrNull { it.lastTimeUsed }?.packageName ?: "unknown"
    } catch (_: Exception) { "unknown" }

    private fun refreshTokens() {
        val p = Prefs(this)
        val body = JSONObject().put("refresh_token", p.refreshToken).toString()
            .toRequestBody("application/json; charset=utf-8".toMediaTypeOrNull())
        val request = Request.Builder().url(p.gateway().https("device/refresh"))
            .post(body).build()
        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: java.io.IOException) {
                handler.postDelayed({ connect() }, 5000)
            }
            override fun onResponse(call: Call, response: Response) {
                val raw = response.body?.string().orEmpty()
                if (response.isSuccessful) runCatching {
                    val data = JSONObject(raw)
                    p.token = data.getString("access_token")
                    p.refreshToken = data.getString("refresh_token")
                    handler.post { connect() }
                    return
                }
                handler.postDelayed({ connect() }, 5000)
            }
        })
    }

    private fun notifyMessage(text: String) {
        (getSystemService(NOTIFICATION_SERVICE) as NotificationManager).notify(
            2, NotificationCompat.Builder(this, CH).setContentTitle("FRIDAY")
                .setContentText(text).setSmallIcon(android.R.drawable.ic_dialog_info).build()
        )
    }

    override fun onDestroy() {
        running = false
        handler.removeCallbacksAndMessages(null)
        replyTimeout = null
        runCatching { controller.stop() }
        runCatching { voice.shutdown() }
        runCatching { media.shutdown() }
        runCatching { audioRouteController.stop() }
        ws?.close(1000, "bye")
        ws = null
        connected = false
        instance = null
        super.onDestroy()
    }

    private fun envelope(type: String, turnId: String? = null): JSONObject =
        JSONObject()
            .put("type", type)
            .put("conversation_id", sessions.conversationId)
            .put("voice_session_id", sessions.voiceSessionId)
            .put("sequence", sessions.nextSequence())
            .apply { if (turnId != null) put("turn_id", turnId) }

    /** A "chat" envelope signed with the Keystore device-identity key
     * (mobile/IMPLEMENTATION_TRACKER.md P0 #9, "signed sequence-numbered
     * event envelopes") — proof this message came from the phone holding
     * the non-exportable private key, not just whoever has the bearer
     * access token. The signed string is built the same way the server
     * reconstructs it (friday_core.security.envelope_payload_string): raw
     * "type:sequence:turn_id:text" concatenation, never the JSON blob
     * itself, so there's no cross-platform JSON re-encoding to keep in
     * sync. Devices still on the legacy shared-device_key pairing have no
     * Keystore keypair the server expects a signature from; the server
     * simply doesn't check "sig" for them, so signing here is harmless
     * either way. */
    private fun signedChatEnvelope(turnId: String, text: String): JSONObject {
        val env = envelope("chat", turnId).put("text", text)
        val sequence = env.getLong("sequence")
        val payload = "chat:$sequence:$turnId:$text"
        runCatching { identity.sign(payload) }.getOrNull()?.let { env.put("sig", it) }
        return env
    }

    private fun startRealtimeVoice() {
        val prefs = Prefs(this)
        if (!hasMic()) {
            emit("failure", "Microphone permission is required")
            return
        }
        if (prefs.bluetoothOnly && !audioRouteController.isReady()) {
            emit("vstate", "waiting_bluetooth")
            return
        }
        media.start(prefs.gateway(), prefs.token)
    }

    private fun handleDurableEvent(webSocket: WebSocket, event: JSONObject, eventType: String) {
        val eventId = event.optLong("id", 0L)
        val eventConversation = event.optString("conversation_id")
        val isRelevant = eventConversation.isEmpty() || eventConversation == sessions.conversationId
        if (isRelevant) {
            val payload = event.optJSONObject("payload") ?: JSONObject()
            when (eventType) {
                "user_turn_committed" -> {
                    emit("heard", payload.optString("text"))
                    // The server already did VAD + turn-completion detection
                    // for the LiveKit path before emitting this — there's no
                    // separate "speech onset" signal for that path (unlike
                    // the local backend's onSpeechStarted), so both fsm
                    // steps land on this one event.
                    handler.post {
                        controller.onUserSpeechDetected()
                        controller.onTurnCommitted()
                    }
                }
                "agent_thinking" -> emit("state", "thinking")
                "listening" -> emit("state", "listening")
                "agent_final" -> {
                    finishPendingVoiceTurn()
                    val body = payload.optString("display_text")
                    emit("reply", body)
                    handler.post {
                        voice.onReplyDeliveredWithoutAudio()
                        controller.onAssistantReplyWithoutAudio()
                    }
                }
            }
        }
        if (eventId > 0L) {
            sessions.lastSeenEventId = eventId
            webSocket.send(envelope("event_ack").put("event_id", eventId).toString())
        }
    }

    private fun armReplyTimeout(turnId: String) {
        replyTimeout?.let(handler::removeCallbacks)
        val timeout = Runnable {
            if (pendingVoiceTurnId == turnId) {
                pendingVoiceTurnId = null
                voice.onTurnDeliveryFailed("FRIDAY did not return a terminal response in time.")
                controller.onTurnDeliveryFailed()
                emit("failure", "Voice turn timed out")
            }
        }
        replyTimeout = timeout
        handler.postDelayed(timeout, 45_000L)
    }

    private fun finishPendingVoiceTurn() {
        pendingVoiceTurnId = null
        replyTimeout?.let(handler::removeCallbacks)
        replyTimeout = null
    }

    private fun failPendingVoiceTurn(reason: String) {
        if (pendingVoiceTurnId == null) return
        finishPendingVoiceTurn()
        handler.post {
            voice.onTurnDeliveryFailed(reason)
            controller.onTurnDeliveryFailed()
        }
        emit("failure", reason)
    }
}
