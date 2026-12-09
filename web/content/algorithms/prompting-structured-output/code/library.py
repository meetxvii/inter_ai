"""Structured output with Pydantic: define the schema once, validate the reply, and reuse the schema in the prompt."""

try:
    from pydantic import BaseModel, Field, ValidationError
except ImportError:  # keep the snippet runnable without the optional dependency
    print("pip install pydantic to run the library version")
else:
    from typing import Literal

    class Person(BaseModel):
        name: str = Field(min_length=1)
        age: int = Field(ge=0, le=130)
        role: Literal["engineer", "designer", "manager"]

    schema = Person.model_json_schema()  # the same definition goes into the prompt
    assert set(schema["required"]) == {"name", "age", "role"}

    ok = Person.model_validate_json('{"name": "Priya Raman", "age": 34, "role": "designer"}')
    assert ok.age == 34

    try:
        Person.model_validate_json('{"name": "Priya Raman", "age": 34, "role": "UX designer"}')
    except ValidationError as err:
        problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in err.errors()]
        assert problems[0].startswith("role")  # this text is what a retry sends back to the model
        print(problems)
