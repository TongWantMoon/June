import os
import re
import time
from typing import List, Dict, Any
'''所有 LLM 调用逻辑统一封装，其他模块只需调用 generate() 即可'''

class LLMInterface:

    def __init__(self, api_key: str = None, base_url: str = None, model: str = None, timeout: int = 30, **kwargs):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", os.getenv("DEEPSEEK_BASE_URL", "https://api.openai.com/v1"))
        self.model = model or os.getenv("LLM_MODEL", "deepseek-v4-pro")
        self.temperature = kwargs.get("temperature", 0.7)
        self.max_tokens = kwargs.get("max_tokens", 2048)
        self.timeout = timeout
        self._client = None

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            import openai
            self._client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to create OpenAI client: {exc}. "
                "Please install openai: pip install openai"
            ) from exc
        return self._client

    def generate(self, messages: List[Dict[str, str]], n: int = 1, stop=None, **kwargs) -> List[str]:

        client = self._ensure_client()
        stop = stop or []
        responses = []
        print(f"[LLM] 正在调用 API: model={self.model}, base_url={self.base_url}")
        for _ in range(n):
            try:
                # 对 DeepSeek V4 模型启用思考模式，否则 API 可能返回空 content
                is_v4 = "v4" in self.model.lower()
                request_kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "stop": stop or None,
                }
                if is_v4:
                    request_kwargs["reasoning_effort"] = "high"
                    request_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
                resp = client.chat.completions.create(**request_kwargs)
                msg = resp.choices[0].message
                text = (msg.content or "").strip()
                reasoning = getattr(msg, "reasoning_content", None)
                finish_reason = resp.choices[0].finish_reason
                print(f"[LLM] API 响应成功, content 长度={len(text)}, finish_reason={finish_reason}, 有 reasoning_content={bool(reasoning)}")
                # 如果 content 为空或太短（V4 常见 content 只有 1-2 个字符），尝试从思维链提取动作
                is_short = len(text) < 30
                has_action = bool(re.search(r"(recommend|ask|clarify|explain)\[.*?\]", text, re.IGNORECASE))
                if (not text or (is_short and not has_action)) and reasoning:
                    extracted = self._extract_action_from_reasoning(reasoning)
                    if extracted and len(extracted) > 10:
                        text = extracted
                        print(f"[LLM] 从 reasoning_content 提取到 Action, 长度={len(text)}")
                responses.append(text)
            except Exception as exc:
                print(f"[LLM] API 调用失败: {exc}")
                responses.append("")

            if len(responses) < n:
                time.sleep(0.5)
        return responses

    def _extract_action_from_reasoning(self, reasoning: str) -> str:
        """当 v4 的 content 为空或太短时，从 reasoning_content 里找 Thought 和 Action。"""
        # 匹配 Thought 1: ... Action 1: recommend[...] 或 Thought: ... Action: recommend[...]
        action_pattern = r"(Thought\s*(?:\d+\s*)?:.*?)(Action\s*(?:\d+\s*)?:\s*(recommend\[.*?\]|ask\[.*?\]|clarify\[.*?\]|explain\[.*?\]))"
        match = re.search(action_pattern, reasoning, re.IGNORECASE | re.DOTALL)
        if match:
            thought = match.group(1).strip()
            action = match.group(2).strip()
            return f"{thought}\n{action}"
        # 兜底：找任意 action[xxx] 格式（数字可选）
        action_match = re.search(r"(Action\s*(?:\d+\s*)?:\s*\w+\[.*?\])", reasoning, re.IGNORECASE | re.DOTALL)
        if action_match:
            return f"Thought: Based on reasoning.\n{action_match.group(1).strip()}"
        return reasoning.strip()[:512]

    def __call__(self, prompts: List[str], **kwargs) -> List[str]:

        results = []
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            out = self.generate(messages, n=1, **kwargs)
            results.append(out[0] if out else "")
        return results


class DeepSeekInterface(LLMInterface):
    def __init__(self, api_key: str = None, model: str = "deepseek-v4-pro", **kwargs):
        super().__init__(
            api_key=api_key,
            base_url="https://api.deepseek.com/v1",
            model=model,
            **kwargs,
        )


class MockLLMInterface:
    """无api时  测试用"""

    def __init__(self, **kwargs):
        self.api_key = "mock"
        self.base_url = "mock"
        self.model = "mock"
        self.temperature = 0.0
        self.max_tokens = 256
        self._step_counter = 0

    def generate(self, messages: List[Dict[str, str]], n: int = 1, stop=None, **kwargs) -> List[str]:

        """提取prompt内容"""
        prompt = ""
        for msg in messages:
            prompt += msg.get("content", "")

        self._step_counter += 1
        '''Critic模式'''
        if "critic" in prompt.lower() or "score" in prompt.lower():
            return ["3"]
        '''Action模式'''
        if "recommend" in prompt.lower() or "action" in prompt.lower():
            if "target" in prompt.lower():
                return [f"Thought {self._step_counter}: I should recommend the target item.\nAction {self._step_counter}: recommend[target_item]"]
            return [f"Thought {self._step_counter}: I should ask for preference.\nAction {self._step_counter}: ask[What genre do you prefer?]"]
        return [f"Thought {self._step_counter}: I need to analyze user intent.\nAction {self._step_counter}: clarify[Please specify your preference.]"]

    def __call__(self, prompts: List[str], **kwargs) -> List[str]:
        results = []
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            out = self.generate(messages, n=1, **kwargs)
            results.append(out[0] if out else "")
        return results
