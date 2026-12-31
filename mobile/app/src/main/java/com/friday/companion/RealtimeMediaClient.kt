package com.friday.companion

import android.content.Context
import io.livekit.android.LiveKit
import io.livekit.android.RoomOptions
import io.livekit.android.e2ee.E2EEOptions
import io.livekit.android.room.Room
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.atomic.AtomicInteger

/**
 * Owns the normal FRIDAY media path: one LiveKit room and microphone track.
 * Subscribed agent audio is rendered automatically by the LiveKit Android SDK.
 */
class RealtimeMediaClient(
    context: Context,
    private val client: OkHttpClient,
    private val sessions: SessionStore,
) {
    enum class State { IDLE, CONNECTING, LISTENING, FAILED }

    var onState: ((State, String?) -> Unit)? = null

    private val appContext = context.applicationContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val generation = AtomicInteger(0)
    private var room: Room? = null
    @Volatile private var starting = false

    fun start(endpoint: GatewayEndpoint, accessToken: String) {
        if (accessToken.isBlank() || room != null || starting) return
        starting = true
        val requestGeneration = generation.incrementAndGet()
        onState?.invoke(State.CONNECTING, null)

        val payload = JSONObject()
            .put("conversation_id", sessions.conversationId)
            .put("voice_session_id", sessions.voiceSessionId)
            .toString()
            .toRequestBody(JSON_MEDIA_TYPE)
        val request = Request.Builder()
            .url(endpoint.https("voice/token"))
            .header("Authorization", "Bearer $accessToken")
            .post(payload)
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                failIfCurrent(requestGeneration, "Voice token request failed: ${e.message}")
            }

            override fun onResponse(call: Call, response: Response) {
                response.use {
                    if (!response.isSuccessful) {
                        failIfCurrent(requestGeneration, "Voice gateway rejected the session (${response.code}).")
                        return
                    }
                    val credentials = runCatching { JSONObject(response.body?.string().orEmpty()) }
                        .getOrElse {
                            failIfCurrent(requestGeneration, "Voice gateway returned invalid credentials.")
                            return
                        }
                    connectRoom(
                        requestGeneration,
                        credentials.optString("url"),
                        credentials.optString("token"),
                        credentials.optString("shared_key"),
                    )
                }
            }
        })
    }

    private fun connectRoom(requestGeneration: Int, serverUrl: String, token: String, sharedKey: String) {
        if (serverUrl.isBlank() || token.isBlank()) {
            failIfCurrent(requestGeneration, "Voice credentials were incomplete.")
            return
        }
        scope.launch {
            try {
                if (requestGeneration != generation.get()) return@launch
                // E2EE (MOBILE-APP-ISSUE.MD P0 #10): if the gateway minted a
                // shared key for this room, frame-encrypt with it — the
                // LiveKit SFU then only ever relays ciphertext. Falls back to
                // an unencrypted room if the gateway didn't send one (older
                // backend), matching the worker's own fail-open behavior
                // rather than refusing to place the call at all.
                val connectedRoom = if (sharedKey.isNotBlank()) {
                    LiveKit.create(appContext, RoomOptions(e2eeOptions = E2EEOptions(sharedKey)))
                } else {
                    LiveKit.create(appContext)
                }
                connectedRoom.connect(serverUrl, token)
                if (requestGeneration != generation.get()) {
                    connectedRoom.disconnect()
                    return@launch
                }
                val microphoneStarted = connectedRoom.localParticipant.setMicrophoneEnabled(true)
                if (!microphoneStarted) {
                    connectedRoom.disconnect()
                    throw IllegalStateException("LiveKit did not publish the microphone track")
                }
                room = connectedRoom
                starting = false
                onState?.invoke(State.LISTENING, null)
            } catch (error: Exception) {
                failIfCurrent(requestGeneration, "Realtime voice failed: ${error.message}")
            }
        }
    }

    fun stop() {
        generation.incrementAndGet()
        starting = false
        val connectedRoom = room
        room = null
        scope.launch {
            runCatching { connectedRoom?.localParticipant?.setMicrophoneEnabled(false) }
            runCatching { connectedRoom?.disconnect() }
            onState?.invoke(State.IDLE, null)
        }
    }

    fun shutdown() {
        generation.incrementAndGet()
        starting = false
        val connectedRoom = room
        room = null
        runBlocking {
            runCatching { connectedRoom?.localParticipant?.setMicrophoneEnabled(false) }
            runCatching { connectedRoom?.disconnect() }
        }
        scope.cancel()
    }

    private fun failIfCurrent(requestGeneration: Int, reason: String) {
        if (requestGeneration != generation.get()) return
        room = null
        starting = false
        onState?.invoke(State.FAILED, reason)
    }

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
    }
}
