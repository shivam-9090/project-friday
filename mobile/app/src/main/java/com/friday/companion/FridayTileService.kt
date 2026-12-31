package com.friday.companion

import android.content.Intent
import android.service.quicksettings.Tile
import android.service.quicksettings.TileService

/**
 * Quick-Settings tile: "Talk to FRIDAY" straight from the notification shade —
 * two swipes and you're in a live voice session, from inside any app.
 */
class FridayTileService : TileService() {

    override fun onStartListening() {
        super.onStartListening()
        qsTile?.apply {
            state = if (FridayService.connected) Tile.STATE_ACTIVE else Tile.STATE_INACTIVE
            label = "Talk to FRIDAY"
            updateTile()
        }
    }

    override fun onClick() {
        super.onClick()
        val i = Intent(this, TalkActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        if (android.os.Build.VERSION.SDK_INT >= 34) {
            startActivityAndCollapse(
                android.app.PendingIntent.getActivity(
                    this, 0, i,
                    android.app.PendingIntent.FLAG_IMMUTABLE or android.app.PendingIntent.FLAG_UPDATE_CURRENT))
        } else {
            // Only reached below API 34. The PendingIntent overload does not
            // exist there, and this overload only throws on 34+ — which the
            // branch above already handles. Lint flags the call site itself,
            // not the guard, hence the explicit id.
            @Suppress("DEPRECATION", "StartActivityAndCollapseDeprecated")
            startActivityAndCollapse(i)
        }
    }
}
