package com.friday.companion

import android.content.Context
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException

/** One R2/R3 action awaiting this phone's biometric approval
 * (mobile/IMPLEMENTATION_TRACKER.md M4). [payloadToSign] is the EXACT
 * string the server will re-derive from its own stored
 * (id, tool_name, arguments) when verifying — sign it verbatim with
 * [DeviceIdentity.sign], never reconstruct it locally: cross-platform JSON
 * re-encoding (float formatting, key order, unicode escaping) is not
 * guaranteed to match byte-for-byte, which would make a legitimate
 * approval fail signature verification. */
data class PendingApproval(
    val id: String,
    val toolName: String,
    val argumentsJson: String,
    val riskLevel: String,
    val expiresAt: String,
    val payloadToSign: String,
)

/** Talks to the `/device/approvals` endpoints — the payload-bound
 * biometric-approval API. Unlike the local-operator `/api/confirmations` tap-to-approve (only
 * trusted because it requires loopback/Tailscale network access), these
 * calls carry the phone's own device JWT and, for approval, a signature
 * from its non-exportable Keystore key over the exact action payload. */
class ApprovalManager(context: Context) {
    private val client = OkHttpClient()
    private val prefs = Prefs(context)

    fun fetchPending(onResult: (List<PendingApproval>) -> Unit, onFailure: (String) -> Unit) {
        val token = prefs.token
        if (token.isBlank()) { onFailure("Not paired"); return }
        val request = Request.Builder()
            .url(prefs.gateway().https("device/approvals/pending"))
            .addHeader("Authorization", "Bearer $token")
            .get().build()
        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                onFailure(e.message ?: "network error")
            }
            override fun onResponse(call: Call, response: Response) = response.use {
                val raw = it.body?.string().orEmpty()
                if (!it.isSuccessful) {
                    onFailure("HTTP ${it.code}")
                    return@use
                }
                val list = runCatching {
                    val arr = JSONArray(raw)
                    (0 until arr.length()).map { i ->
                        val o = arr.getJSONObject(i)
                        PendingApproval(
                            id = o.getString("id"),
                            toolName = o.getString("tool_name"),
                            argumentsJson = (o.optJSONObject("arguments") ?: JSONObject()).toString(),
                            riskLevel = o.optString("risk_level"),
                            expiresAt = o.optString("expires_at"),
                            payloadToSign = o.getString("payload_to_sign"),
                        )
                    }
                }.getOrElse { emptyList() }
                onResult(list)
            }
        })
    }

    /** [signature] is a base64 ECDSA signature over the approval's exact
     * `payloadToSign`, produced by `DeviceIdentity.sign()` after a
     * successful BiometricPrompt. Pass null to reject — a rejection grants
     * no capability, so it needs the device JWT but not a signature. */
    fun submitDecision(approvalId: String, signature: String?, onResult: (Boolean) -> Unit) {
        val token = prefs.token
        if (token.isBlank()) { onResult(false); return }
        val path = if (signature != null) "device/approvals/$approvalId/approve"
        else "device/approvals/$approvalId/reject"
        val bodyJson = if (signature != null) JSONObject().put("signature", signature) else JSONObject()
        val body = bodyJson.toString()
            .toRequestBody("application/json; charset=utf-8".toMediaTypeOrNull())
        val request = Request.Builder()
            .url(prefs.gateway().https(path))
            .addHeader("Authorization", "Bearer $token")
            .post(body).build()
        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) = onResult(false)
            override fun onResponse(call: Call, response: Response) = response.use { onResult(it.isSuccessful) }
        })
    }
}
