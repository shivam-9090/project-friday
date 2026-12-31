package com.friday.companion

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ResolveInfo
import android.net.Uri
import android.os.Build
import android.provider.ContactsContract
import android.telephony.SmsManager
import androidx.core.content.ContextCompat
import org.json.JSONObject

/** Executes the action commands FRIDAY sends from the PC and returns a result. */
object PhoneActions {

    fun handle(ctx: Context, type: String, o: JSONObject): String = try {
        when (type) {
            "open_app" -> openApp(ctx, o.optString("name"))
            "open_url" -> openUrl(ctx, o.optString("url"))
            "call" -> call(ctx, o.optString("to"))
            "sms" -> sms(ctx, o.optString("to"), o.optString("text"))
            "uninstall" -> uninstall(ctx, o.optString("name"))
            "list_apps" -> listApps(ctx)
            else -> "unknown phone command: $type"
        }
    } catch (e: Exception) {
        "couldn't do that on the phone: ${e.message}"
    }

    private fun launchable(ctx: Context): List<ResolveInfo> {
        val i = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        return ctx.packageManager.queryIntentActivities(i, 0)
    }

    /** fuzzy-match an installed app by label -> (label, package) */
    private fun findApp(ctx: Context, name: String): Pair<String, String>? {
        val pm = ctx.packageManager
        val n = name.trim().lowercase()
        var partial: Pair<String, String>? = null
        for (ri in launchable(ctx)) {
            val label = ri.loadLabel(pm).toString()
            val pkg = ri.activityInfo.packageName
            if (label.lowercase() == n) return label to pkg
            if (partial == null && (label.lowercase().contains(n) || pkg.lowercase().contains(n)))
                partial = label to pkg
        }
        return partial
    }

    private fun openApp(ctx: Context, name: String): String {
        val app = findApp(ctx, name) ?: return "i couldn't find an app called \"$name\""
        val launch = ctx.packageManager.getLaunchIntentForPackage(app.second)
            ?: return "couldn't open ${app.first}"
        launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        ctx.startActivity(launch)
        return "opened ${app.first}"
    }

    private fun openUrl(ctx: Context, url: String): String {
        val u = if (url.startsWith("http")) url else "https://$url"
        ctx.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(u)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        return "opened $u"
    }

    private fun resolveNumber(ctx: Context, to: String): String? {
        val digits = to.filter { it.isDigit() || it == '+' }
        if (digits.length >= 5 && to.count { it.isLetter() } <= 1) return digits  // already a number
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.READ_CONTACTS)
            != PackageManager.PERMISSION_GRANTED) return null
        ctx.contentResolver.query(
            ContactsContract.CommonDataKinds.Phone.CONTENT_URI,
            arrayOf(ContactsContract.CommonDataKinds.Phone.NUMBER),
            "${ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME} LIKE ?",
            arrayOf("%$to%"), null,
        )?.use { if (it.moveToFirst()) return it.getString(0) }
        return null
    }

    private fun call(ctx: Context, to: String): String {
        val num = resolveNumber(ctx, to) ?: return "i couldn't find a number for \"$to\""
        val canCall = ContextCompat.checkSelfPermission(ctx, Manifest.permission.CALL_PHONE) ==
            PackageManager.PERMISSION_GRANTED
        val action = if (canCall) Intent.ACTION_CALL else Intent.ACTION_DIAL
        ctx.startActivity(Intent(action, Uri.parse("tel:$num")).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        return if (canCall) "calling $to" else "opened the dialer for $to — tap call"
    }

    private fun sms(ctx: Context, to: String, text: String): String {
        val num = resolveNumber(ctx, to) ?: return "i couldn't find a number for \"$to\""
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.SEND_SMS)
            != PackageManager.PERMISSION_GRANTED) return "i need sms permission — grant it in the app"
        val sm = if (Build.VERSION.SDK_INT >= 31) ctx.getSystemService(SmsManager::class.java)
                 else @Suppress("DEPRECATION") SmsManager.getDefault()
        sm.sendTextMessage(num, null, text, null, null)
        return "texted $to"
    }

    private fun uninstall(ctx: Context, name: String): String {
        val app = findApp(ctx, name) ?: return "i couldn't find an app called \"$name\""
        ctx.startActivity(
            Intent(Intent.ACTION_DELETE, Uri.parse("package:${app.second}"))
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
        )
        return "asked to uninstall ${app.first} — confirm on your phone"
    }

    private fun listApps(ctx: Context): String {
        val pm = ctx.packageManager
        val names = launchable(ctx).map { it.loadLabel(pm).toString() }.distinct().sorted()
        return "installed apps (${names.size}): " + names.joinToString(", ")
    }
}
