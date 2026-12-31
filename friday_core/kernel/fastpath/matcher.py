"""friday_core/kernel/fastpath/matcher.py

FastPath Matcher — parses user commands to match known compiled workflows.

Performs normalization and matches against registered pattern templates with
parameter extraction. Examples:
  "start work on {project}" -> matches "start work on project-friday"
  "open vscode" -> matches "open vscode"
"""
from __future__ import annotations

import re
from typing import Any


class FastPathMatcher:
    """Matches user queries to registered .fbc workflows and extracts arguments."""

    def __init__(self):
        # List of tuples: (pattern_regex, workflow_name, param_names)
        self._patterns: list[tuple[re.Pattern, str, list[str]]] = []

    def register_pattern(self, template: str, workflow_name: str) -> None:
        """Register a template like 'start work on {project}' to a workflow name.

        Args:
            template: String pattern with optional '{param}' placeholders.
            workflow_name: Target FBCProgram name.
        """
        # Convert template to regex pattern and extract parameter names
        param_names = re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", template)
        
        # Escape template but keep placeholders
        regex_str = re.escape(template)
        for name in param_names:
            escaped_placeholder = re.escape(f"{{{name}}}")
            # Replace placeholder with regex capture group matching anything except slash/newline
            regex_str = regex_str.replace(escaped_placeholder, r"(?P<{}>.+)".format(name))
            
        # Match full string case-insensitively
        pattern = re.compile(f"^{regex_str}$", re.IGNORECASE)
        self._patterns.append((pattern, workflow_name, param_names))

    def match(self, user_text: str) -> tuple[str, dict[str, Any]] | None:
        """Match user text to a registered workflow.

        Returns:
            Tuple of (workflow_name, extracted_inputs) or None if no match.
        """
        normalized = self.normalize(user_text)
        if not normalized:
            return None

        for pattern, workflow_name, _ in self._patterns:
            match_obj = pattern.match(normalized)
            if match_obj:
                # Extract parameters
                inputs = match_obj.groupdict()
                # Clean parameter values
                inputs = {k: v.strip() for k, v in inputs.items() if v}
                return workflow_name, inputs

        return None

    @staticmethod
    def normalize(text: str) -> str:
        """Clean and normalize user text for reliable matching."""
        if not text:
            return ""
        text = text.strip().lower()
        # Remove trailing punctuation
        text = re.sub(r"[.!?]+$", "", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text)
        return text.strip()
