"""Evidence-based answer verification.

After an answer is generated, Claude is asked (with structured JSON output) to
split it into factual claims and judge each one against the retrieved excerpts.
This *reduces* the risk of presenting unsupported statements as facts; it does
not and cannot guarantee that hallucinations are eliminated.
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from modules.claude_client import ClaudeClient
from utils.exceptions import ClaudeError

logger = logging.getLogger(__name__)

SupportStatus = Literal["Supported", "Partially Supported", "Not Supported"]

VERIFICATION_DISCLAIMER = (
    "Verification is performed by an AI model comparing the answer with the retrieved excerpts. "
    "It reduces, but does not eliminate, the risk of errors."
)


class ClaimVerification(BaseModel):
    claim: str
    status: SupportStatus
    evidence: list[str] = Field(default_factory=list, description="Source labels such as 'S1'")
    explanation: str = ""


class VerificationResult(BaseModel):
    claims: list[ClaimVerification] = Field(default_factory=list)
    overall_status: SupportStatus = "Supported"

    @property
    def unsupported_claims(self) -> list[ClaimVerification]:
        return [c for c in self.claims if c.status == "Not Supported"]

    @property
    def counts(self) -> dict[str, int]:
        counts = {"Supported": 0, "Partially Supported": 0, "Not Supported": 0}
        for claim in self.claims:
            counts[claim.status] += 1
        return counts

    def recompute_overall(self) -> "VerificationResult":
        """Derive the overall status from the claim statuses (don't trust the model blindly)."""
        if not self.claims:
            self.overall_status = "Supported"
            return self
        counts = self.counts
        if counts["Supported"] == len(self.claims):
            self.overall_status = "Supported"
        elif counts["Not Supported"] > len(self.claims) / 2:
            self.overall_status = "Not Supported"
        else:
            self.overall_status = "Partially Supported"
        return self


VERIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "status": {"type": "string",
                               "enum": ["Supported", "Partially Supported", "Not Supported"]},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                    "explanation": {"type": "string"},
                },
                "required": ["claim", "status", "evidence", "explanation"],
                "additionalProperties": False,
            },
        },
        "overall_status": {"type": "string",
                           "enum": ["Supported", "Partially Supported", "Not Supported"]},
    },
    "required": ["claims", "overall_status"],
    "additionalProperties": False,
}


class AnswerVerifier:
    def __init__(self, claude: ClaudeClient, prompt_template: str, effort: str = "low"):
        self.claude = claude
        self.prompt_template = prompt_template
        self.effort = effort

    def verify(self, answer: str, context: str) -> VerificationResult:
        """Check ``answer`` against the labelled ``context``. Raises ClaudeError on API failure."""
        prompt = self.prompt_template.format(context=context, answer=answer)
        response = self.claude.complete(
            system="You are a careful fact-checker that returns JSON only.",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=6000,
            effort=self.effort,
            json_schema=VERIFICATION_SCHEMA,
        )
        return self.parse(response.text)

    @staticmethod
    def parse(text: str) -> VerificationResult:
        raw = (text or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            raw = raw[raw.find("{"):]
        try:
            data = json.loads(raw)
            result = VerificationResult.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning("Verification output could not be parsed: %s", exc.__class__.__name__)
            raise ClaudeError("The verification step returned an unexpected format.") from exc
        for claim in result.claims:
            claim.evidence = [e.strip("[] ") for e in claim.evidence if e.strip("[] ")]
        return result.recompute_overall()
