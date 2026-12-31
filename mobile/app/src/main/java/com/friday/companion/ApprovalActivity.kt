package com.friday.companion

import android.os.Build
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.biometric.BiometricManager
import androidx.biometric.BiometricPrompt
import androidx.core.content.ContextCompat

/**
 * Payload-bound biometric approval for an R2/R3 action
 * (mobile/IMPLEMENTATION_TRACKER.md M4). Opened from the pending-approval
 * notification `ApprovalPoller` posts. "Approve" requires a fresh
 * `BiometricPrompt` success, then signs the server-issued `payloadToSign`
 * with the Keystore-resident device identity — the exact same key used for
 * device auth (`DeviceIdentity`) — so the signature can only ever have come
 * from this phone's owner approving this specific action, not a stolen
 * access token or a tap from a compromised network position.
 */
class ApprovalActivity : AppCompatActivity() {

    private val identity = DeviceIdentity()
    private lateinit var approvals: ApprovalManager
    private lateinit var statusText: TextView

    private var approvalId: String = ""
    private var payloadToSign: String = ""

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_approval)
        if (Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true); setTurnScreenOn(true)
        }
        approvals = ApprovalManager(this)

        approvalId = intent.getStringExtra(EXTRA_APPROVAL_ID).orEmpty()
        val toolName = intent.getStringExtra(EXTRA_TOOL_NAME).orEmpty()
        val argsJson = intent.getStringExtra(EXTRA_ARGS_JSON).orEmpty()
        val riskLevel = intent.getStringExtra(EXTRA_RISK_LEVEL).orEmpty()
        payloadToSign = intent.getStringExtra(EXTRA_PAYLOAD).orEmpty()

        if (approvalId.isEmpty() || payloadToSign.isEmpty()) {
            toast("This approval request is no longer valid")
            finish(); return
        }

        findViewById<TextView>(R.id.approvalRisk).text = "$riskLevel ACTION"
        findViewById<TextView>(R.id.approvalTool).text = "FRIDAY wants to run:\n$toolName"
        findViewById<TextView>(R.id.approvalArgs).text = argsJson
        statusText = findViewById(R.id.approvalStatus)

        findViewById<Button>(R.id.approvalDeny).setOnClickListener { deny() }
        findViewById<Button>(R.id.approvalApprove).setOnClickListener { requestBiometricApproval() }
    }

    private fun requestBiometricApproval() {
        val manager = BiometricManager.from(this)
        val canAuthenticate = manager.canAuthenticate(BiometricManager.Authenticators.BIOMETRIC_STRONG)
        if (canAuthenticate != BiometricManager.BIOMETRIC_SUCCESS) {
            toast("No biometric unlock is set up on this phone — cannot approve")
            return
        }

        val executor = ContextCompat.getMainExecutor(this)
        val prompt = BiometricPrompt(
            this, executor,
            object : BiometricPrompt.AuthenticationCallback() {
                override fun onAuthenticationSucceeded(result: BiometricPrompt.AuthenticationResult) {
                    signAndApprove()
                }
                override fun onAuthenticationError(errorCode: Int, errString: CharSequence) {
                    statusText.text = "Approval cancelled"
                }
                override fun onAuthenticationFailed() {
                    statusText.text = "Fingerprint/face not recognized — try again"
                }
            },
        )
        val promptInfo = BiometricPrompt.PromptInfo.Builder()
            .setTitle("Approve FRIDAY action")
            .setSubtitle("Confirm it's you before this action runs")
            .setAllowedAuthenticators(BiometricManager.Authenticators.BIOMETRIC_STRONG)
            .setNegativeButtonText("Cancel")
            .build()
        prompt.authenticate(promptInfo)
    }

    private fun signAndApprove() {
        statusText.text = "Signing…"
        val signature = runCatching { identity.sign(payloadToSign) }
            .getOrElse {
                statusText.text = "Could not sign: ${it.message}"
                return
            }
        approvals.submitDecision(approvalId, signature) { ok ->
            runOnUiThread {
                toast(if (ok) "Approved" else "The server rejected this approval")
                finish()
            }
        }
    }

    private fun deny() {
        statusText.text = "Denying…"
        approvals.submitDecision(approvalId, null) { ok ->
            runOnUiThread {
                toast(if (ok) "Denied" else "Could not reach FRIDAY gateway")
                finish()
            }
        }
    }

    private fun toast(message: String) = Toast.makeText(this, message, Toast.LENGTH_SHORT).show()

    companion object {
        const val EXTRA_APPROVAL_ID = "approval_id"
        const val EXTRA_TOOL_NAME = "tool_name"
        const val EXTRA_ARGS_JSON = "args_json"
        const val EXTRA_RISK_LEVEL = "risk_level"
        const val EXTRA_PAYLOAD = "payload_to_sign"
    }
}
