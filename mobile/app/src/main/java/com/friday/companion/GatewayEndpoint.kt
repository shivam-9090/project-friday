package com.friday.companion

/** One authoritative paired-device gateway for HTTP and WebSocket control. */
data class GatewayEndpoint(
    val host: String,
    val port: Int = 443,
) {
    init {
        require(host.isNotBlank()) { "Gateway host is required" }
        require(port in 1..65535) { "Gateway port is invalid" }
    }

    private val normalizedHost: String = host.trim()
        .removePrefix("https://")
        .removePrefix("http://")
        .removePrefix("wss://")
        .removePrefix("ws://")
        .substringBefore('/')
        .substringBefore(':')

    private val authority: String
        get() = if (port == 443) normalizedHost else "$normalizedHost:$port"

    fun https(path: String): String = "https://$authority/${path.trimStart('/')}"

    fun websocket(): String = "wss://$authority/ws"
}
