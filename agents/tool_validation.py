
from dataclasses import dataclass, field

from jsonschema import Draft202012Validator


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)


class ToolArgumentValidator:

    def __init__(self, tool_schemas: list[dict]):
        self.validators = {}

        for schema in tool_schemas:
            function = schema["function"]
            parameters = dict(function.get("parameters", {}))

            parameters.setdefault("type", "object")
            parameters.setdefault("additionalProperties", False)

            Draft202012Validator.check_schema(parameters)

            self.validators[function["name"]] = (
                Draft202012Validator(parameters)
            )

    def validate(
        self,
        name: str,
        arguments: dict,
    ) -> ValidationResult:

        if name not in self.validators:
            return ValidationResult(
                False,
                [f"Unknown tool: {name}"],
            )

        if not isinstance(arguments, dict):
            return ValidationResult(
                False,
                ["Tool arguments must be an object"],
            )

        errors = []

        for error in self.validators[name].iter_errors(arguments):
            location = ".".join(map(str, error.absolute_path))
            errors.append(
                f"{location or 'arguments'}: {error.message}"
            )

        return ValidationResult(not errors, errors)


@dataclass
class EntityRegistry:
    entities: dict[str, set[str]] = field(default_factory=dict)

    def observe(self, entity_type: str, identifier: str):
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Invalid entity identifier")

        self.entities.setdefault(entity_type, set()).add(identifier)

    def contains(self, entity_type: str, identifier: str) -> bool:
        return identifier in self.entities.get(entity_type, set())

    def validate(
        self,
        entity_type: str,
        identifier: str,
    ) -> ValidationResult:

        if self.contains(entity_type, identifier):
            return ValidationResult(True)

        return ValidationResult(
            False,
            [f"Unverified {entity_type} identifier: {identifier}"],
        )
