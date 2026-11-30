#imports for abstract interfaces
from abc import ABC, abstractmethod
import json
import urllib.request

class BaseModel(ABC):
    #everyone that uses basemodel must use this method
    @abstractmethod
    def generate(self, system_prompt: str, input_txt: str) -> str:
        pass

#old mock model
class MockModel(BaseModel):
    def __init__(self):
        #mock dictionary for tests
        self.mock_responses = {
            "tall": "Positive",
            "short": "Negative",
            "average": "Neutral"
        }

    def generate(self, system_prompt: str, input_txt: str) -> str:
        if "expert prompt engineer" in input_txt.lower():
            return "Classify sentiment as Positive, Negative, or Neutral. Pay extra attention to customer service feedback."

        #looking for a key word to return a mocked sentiment
        for key, value in self.mock_responses.items():
            if key in input_txt.lower():
                return value
        return "Positive"


#llm ollama class
class OllamaModel (BaseModel):

    def __init__(
            self,
            model_name: str = "qwen2.5:3b",
            host: str = "localhost:11434",
    ):
        self.model_name = model_name
        self.url = f"{host}/api/generate"

    #generation of answers
    def generate(self, system_prompt: str, input_txt: str) -> str:
        prompt_pld = {
            "model": self.model_name,
            "system": system_prompt,
            "prompt": input_txt,

            #decided to show the message with streaming speed and not once completed at the end
            "stream": True,
            "options": {"temperature": 0.3},
        }

        data = json.dumps(prompt_pld).encode("utf-8")
        req = urllib.request.Request(
            self.url, data=data, headers={"Content-Type": "application/json"}
        )

        #dealing with connection errors
        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read().decode("utf-8"))
                return result.get("response", "").strip()
        except Exception as e:
            print(f"[OllamaModel Error]: Cant' connecto to Ollama: {e}")
            return "Error: LLM Generation failed"