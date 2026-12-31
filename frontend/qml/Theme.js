.pragma library

// FRIDAY desktop semantic palette. Change these values to retheme the HUD.
var background = "#04070d"
var backgroundRaised = "#080d16"
var panel = "#05090f"
var input = "#070d16"
var textPrimary = "#e8f4ff"
var textSecondary = "#cfe6ff"
var textBody = "#dfe8f3"
var textMuted = "#5d6b80"
var textSubtle = "#7d8da3"
var accentIdle = "#46e6ff"
var accentThinking = "#ffc24a"
var accentSpeaking = "#62f7b5"
var accentLoading = "#9fb0c4"
var danger = "#ff5d5d"
var recording = "#ff4d4d"
var userBubble = "#10283d"
var assistantBubble = "#0b1a26"
var systemBubble = "#3a1f1f"
var userBorder = "#1d4a66"
var systemBorder = "#5a2b2b"
var userLabel = "#5ec8ff"

function accentForMode(mode) {
    if (mode === "thinking") return accentThinking
    if (mode === "speaking") return accentSpeaking
    if (mode === "loading") return accentLoading
    return accentIdle
}
