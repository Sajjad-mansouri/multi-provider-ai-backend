from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    name: str
    version: str
    system_instruction: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Prompt template name cannot be empty.")

        if not self.version.strip():
            raise ValueError("Prompt template version cannot be empty.")

        if not self.system_instruction.strip():
            raise ValueError("Prompt system instruction cannot be empty.")
