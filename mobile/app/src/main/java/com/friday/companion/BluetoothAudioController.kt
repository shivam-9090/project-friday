package com.friday.companion

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.*
import android.os.Build
import android.os.Handler
import android.os.Looper
import androidx.core.content.ContextCompat

/**
 * Owns the communication audio route. Only devices with an actual microphone
 * count; an A2DP speaker connection alone is intentionally rejected.
 */
class BluetoothAudioController(private val context: Context) {

    data class State(val connected: Boolean, val name: String = "No earbuds")

    var onState: ((State) -> Unit)? = null
    private val audio = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val main = Handler(Looper.getMainLooper())
    private var current = State(false)

    private val callback = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>) = refresh()
        override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>) = refresh()
    }

    fun start() {
        audio.registerAudioDeviceCallback(callback, main)
        refresh()
    }

    fun stop() {
        runCatching { audio.unregisterAudioDeviceCallback(callback) }
        releaseRoute()
    }

    fun isReady(): Boolean = current.connected

    fun refresh() {
        val device = bluetoothInputs().firstOrNull()
        val next = if (device == null) State(false) else State(true, deviceLabel(device))
        if (next != current) {
            current = next
            if (next.connected) selectRoute(device!!) else releaseRoute()
            onState?.invoke(next)
        } else if (next.connected && device != null) {
            selectRoute(device)
        }
    }

    private fun bluetoothInputs(): List<AudioDeviceInfo> =
        audio.getDevices(AudioManager.GET_DEVICES_INPUTS).filter {
            it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                (Build.VERSION.SDK_INT >= 31 && it.type == AudioDeviceInfo.TYPE_BLE_HEADSET)
        }

    private fun deviceLabel(device: AudioDeviceInfo): String {
        val allowed = Build.VERSION.SDK_INT < 31 ||
            ContextCompat.checkSelfPermission(context, Manifest.permission.BLUETOOTH_CONNECT) ==
            PackageManager.PERMISSION_GRANTED
        return if (allowed) device.productName?.toString()?.takeIf { it.isNotBlank() } ?: "Bluetooth microphone"
        else "Bluetooth microphone"
    }

    private fun selectRoute(device: AudioDeviceInfo) {
        audio.mode = AudioManager.MODE_IN_COMMUNICATION
        if (Build.VERSION.SDK_INT >= 31) {
            runCatching { audio.setCommunicationDevice(device) }
        } else {
            @Suppress("DEPRECATION")
            runCatching {
                audio.startBluetoothSco()
                audio.isBluetoothScoOn = true
            }
        }
    }

    private fun releaseRoute() {
        if (Build.VERSION.SDK_INT >= 31) {
            runCatching { audio.clearCommunicationDevice() }
        } else {
            @Suppress("DEPRECATION")
            runCatching {
                audio.stopBluetoothSco()
                audio.isBluetoothScoOn = false
            }
        }
        audio.mode = AudioManager.MODE_NORMAL
    }
}
