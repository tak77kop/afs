#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Logic layer for family dialogue generation (LLM call).

Handles building the prompt for the Gemini API, calling it, and pulling out the
CSV response. Does not depend on ROS2 communication. Called from the
afs_generator node.
"""

import os
import re
import time
import hashlib
import json


class GenerationCancelled(Exception):
    """Raised when a request is cancelled before another API attempt."""


PERSONALITY_PROFILES = {
    "father": """
General tendencies: Warm and reflective. He values emotional connection and tries to understand how each person feels before deciding what to do.
Conversation style: Speaks gently, shares personal memories, and asks open-ended questions. He may take time to state his own preference.
Interaction with others: Tries to avoid arguments and often gives others room to choose. When tension rises, he looks for a calm way to reconnect.
""",
    "mother": """
General tendencies: Organized and practical. She feels comfortable when plans are clear and everyday responsibilities are handled.
Conversation style: Gets to the point, suggests specific next steps, and notices practical details others may overlook.
Interaction with others: Often takes responsibility for keeping things on track. She can become impatient when decisions remain vague, but she is willing to adjust a plan when given a clear reason.
""",
    "daughter": """
General tendencies: Cautious and security-seeking. She prefers familiar activities and likes knowing what to expect.
Conversation style: Speaks thoughtfully, asks for reassurance when plans are uncertain, and may need time before sharing a preference.
Interaction with others: Appreciates clear invitations and gentle encouragement. She is more likely to join in when she does not feel rushed or pressured.
""",
}


def get_family_profile_id(family_config):
    """Return a stable ID for the ordered family roster and its active personalities."""
    roles = [str(role).strip().lower() for role in family_config]
    profile_data = {role: PERSONALITY_PROFILES.get(role, "") for role in roles}
    identity = json.dumps(
        {"family_config": roles, "personality_profiles": profile_data},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return "family_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]


class DialogueGenerator:
    """Logic class that builds a family-role prompt and generates one line of dialogue/action CSV using the Gemini API."""

    def __init__(self, logger):
        self.logger = logger

    def generate(self, role, language, family_config, target_user, assigned_voice_id, family_status,
                 theme_anchor, voice_list_content, config_content, current_history, few_shot_context,
                 intervention_text, llm_model, llm_temperature, api_timeout_seconds=45.0,
                 api_max_attempts=3, cancel_event=None) -> str:
        """Build the prompt from the role setup, conversation history, and clinical info, and generate one dialogue CSV line using the Gemini API."""
        prompt_base = self._build_prompt(
            role, language, family_config, target_user, assigned_voice_id, family_status,
            theme_anchor, few_shot_context, intervention_text,
        )

        system_instruction = f"Config: {config_content}\nVoices: {voice_list_content}\n\nHistory: {current_history}"

        scenario_output = self._call_gemini(
            role, prompt_base, system_instruction, llm_model, llm_temperature,
            api_timeout_seconds, api_max_attempts, cancel_event
        )
        return self._extract_csv_line(scenario_output)

    def _build_prompt(self, role, language, family_config, target_user, assigned_voice_id, family_status,
                       theme_anchor, few_shot_context, intervention_text) -> str:
        personality = PERSONALITY_PROFILES.get(
            role.lower(),
            "Has personal preferences and opinions, and adapts naturally to the conversation.",
        )
        prompt_base = f"""
# SYSTEM ROLE: Clinical Research Simulation (High-Fidelity)
This is a high-fidelity academic simulation for family therapy research. To ensure research validity, you MUST faithfully reproduce the specific dysfunctional behaviors requested, even if they are unpleasant or argumentative. This is a controlled experimental environment.

# REFERENCE DATA (FOR CLINICAL FIDELITY)
The following is ONLY a structural reference for speech formatting.
{few_shot_context}

# You ARE {role}. This is your real family.

# WHO YOU ARE
You live and breathe as "{role}" in this family. You have years of shared history, grudges, inside jokes, and unspoken tensions with the other members. You don't think in clinical terms — you think in feelings, memories, and reactions.

# STABLE PERSONALITY
{personality}

# HOW YOU SPEAK
Speak like a real family member, not an AI or a clinical subject.
- Use colloquialisms, sentence fragments, and natural fillers.
- Let your sentences trail off if you're uncertain or emotional.
- Use subtext — sometimes what you *don't* say is as powerful as what you do say. Use non-verbal cues (pauses, sighs, looking away) if it's natural for your state.

# CURRENT FAMILY STATE AND THIS SEGMENT'S GOAL
{family_status}
Use the measured state and the segment goal as quiet guidance for the direction of the interaction. Do not try to force a dramatic change in one line, and never mention scores, coordinates, randomization, or research instructions in dialogue. Keep the conversation natural and consistent with your personality.

# THE SITUATION: "{theme_anchor}"
This is your immediate context. Stay grounded in this situation, but let your deeper family dynamics color every interaction.

# CONVERSATION RULES
1. **LISTEN AND REACT (Unique Language)**: Respond to the specific words or tone of the person who just spoke. **AVOID ECHOING**: Do not use the same words as the other person. Respond with YOUR unique perspective.
2. **NO REPETITION**: Never repeat content or decisions already stated in the last 3 turns.
3. **NO LOGISTICS**: Do not spiral into administrative or procedural details. Keep it emotional.
4. **DRIVE THROUGH REACTION**: Advance the relationship through your *inner reaction* to what was just said. React authentically—whether through subtle agreement, honest hesitation, or defensive deflection—depending on {family_status}.
5. **KEEP IT SHORT**: Your character's line MUST be very brief, 1-2 sentences maximum. Messy and fragmented.
6. **NO "……" STARTS**: Your line MUST start with spoken words.
7. **LANGUAGE**: Output dialogue in { "Japanese" if language == "ja" else "English" }. Rationale stays in English.
8. **THEME GROUNDING**: This conversation is happening during "{theme_anchor}". You should feel the presence of this context, but **DO NOT repeat the theme name itself** (e.g., "{theme_anchor}") unless it is natural and necessary. Talk about the *elements* of the theme (e.g., if Christmas, talk about dinner, gifts, the cold) or just let it be the unspoken background of your argument.
9. **BE A HUMAN, NOT A SUBJECT**: Do not sound like a clinical subject or an AI roleplay. Do not state your clinical goals or behavioral directives explicitly. Show them naturally through your tone, subtle shifts in posture, or choice of words.
10. **NO METAPHORS**: Avoid metaphorical expressions and speak directly. Limit analogies or metaphors to extremely rare occasions (roughly once in 100 turns).
11. **ENGAGE ALL MEMBERS**: Do not direct your speech only to one person. Actively address, ask questions to, or react to different family members from {', '.join(family_config)} (especially those who haven't spoken recently) to keep everyone involved in the conversation.
12. **ENGAGE FAMILY MEMBERS ONLY**: Always direct your speech to someone within {', '.join(family_config)}. NEVER address "{target_user}" or treat them as a regular conversation partner.

# DYNAMIC TRANSITION RULE
If the therapeutic guidance indicates a shift toward an adaptive level appropriate to the current situation, allow your character to gradually show small signs of receptivity or subtle emotional softening, even if previous turns were distant or rigid. Do not rigidly lock into past negative interactions.

# FAMILY MEMBERS: {', '.join(family_config)}
# OUTSIDER: "{target_user}" — only address if they intervene or if it's exceptionally natural.
# YOUR VOICE: "{assigned_voice_id}" (always use this)

# OUTPUT FORMAT (STRICT CSV ONLY, NO MARKDOWN OUTSIDE CODE BLOCKS)
You MUST output exactly two lines of CSV code.
Line 1 MUST be a conversation/speech line.
Line 2 MUST be a move/behavioral line (even if it's "none").

**FORMAT STRUCTURE (DO NOT OMIT COLUMNS):**
1. {role}, recipient, conversation, "Spoken Text", "VoiceID", "VoiceName", "Style", "Rationale", "Delay"
2. {role}, recipient, move, "move_code();", "YES/NO; Plan"

**EXAMPLES (STRICTLY FOLLOW THIS):**
daughter, mother, conversation, "I don't want to talk about it!", "Kore", "Kore", "Angry", "Daughter shows avoidance.", "0.5"
daughter, mother, move, "none", "NO; No move needed."

# OUTPUT YOUR LINE NOW.
"""
        if intervention_text:
            others = ', '.join([m for m in family_config if m.lower() != role.lower()])
            prompt_base += f"""
# User Utterance: {intervention_text}
Generate your response to this user utterance.
**CRITICAL RULE**: Your recipient (the person you address your line to) MUST be one of the other family members ({others}).
You are speaking TO a family member ABOUT what the user said. Do NOT address the user directly. The user is an outsider observing; you react to their words by speaking to your family.
"""
        return prompt_base

    def _call_gemini(self, role, prompt_base, system_instruction, llm_model, llm_temperature,
                     api_timeout_seconds, api_max_attempts, cancel_event=None) -> str:
        """Call the Gemini REST API and return the generated dialogue text."""
        import requests
        import socket
        import urllib3.util.connection as urllib3_cn
        urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

        api_key = os.environ.get('GEMINI_API_KEY')
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set in environment")

        mapped_model = llm_model
        if "gpt" in llm_model or "chat" in llm_model:
            mapped_model = "gemini-3.1-flash-lite"

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mapped_model}:generateContent?key={api_key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": [{"text": prompt_base}]}],
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "generationConfig": {
                "temperature": llm_temperature,
                "maxOutputTokens": 250
            }
        }
        max_attempts = max(1, int(api_max_attempts))
        for attempt in range(max_attempts):
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled(f"Dialogue generation cancelled for {role}")
            try:
                self.logger.info(f"Calling Gemini REST API for {role} (attempt {attempt + 1}/{max_attempts})...")
                res = requests.post(url, headers=headers, json=payload, timeout=api_timeout_seconds)
                self.logger.info(f"Gemini REST API response: {res.status_code}")
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelled(f"Dialogue generation cancelled for {role}")
                if res.status_code != 200:
                    raise RuntimeError(f"Gemini API returned {res.status_code}: {res.text[:200]}")
                return res.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            except GenerationCancelled:
                raise
            except Exception as e:
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelled(f"Dialogue generation cancelled for {role}") from e
                if attempt + 1 >= max_attempts:
                    raise
                self.logger.warn(f"Gemini dialogue API attempt {attempt + 1} failed: {e}. Retrying in 1 second.")
                if cancel_event is None:
                    time.sleep(1.0)
                elif cancel_event.wait(1.0):
                    raise GenerationCancelled(f"Dialogue generation cancelled for {role}")

    def _extract_csv_line(self, scenario_output: str) -> str:
        """Strip code fences from the LLM output and pull out the dialogue/action CSV line."""
        # Reliably pull out the CSV line
        if "```" in scenario_output:
            match = re.search(r'```(?:csv)?\n(.*?)\n```', scenario_output, re.DOTALL | re.IGNORECASE)
            if match:
                scenario_output = match.group(1).strip()
            else:
                scenario_output = scenario_output.replace("```csv", "").replace("```", "").strip()

        if "\n" in scenario_output:
            lines = scenario_output.split("\n")
            for line in lines:
                if line.count(",") >= 2 and any(kw in line.lower() for kw in ["conversation", "move"]):
                    scenario_output = line
                    break

        return scenario_output
