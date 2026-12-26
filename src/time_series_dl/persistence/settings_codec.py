from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import cast

from dataclass_initializer import DataclassInitializer

from .encoded_value import EncodedValue


class SettingsCodec:
    """
    Converts settings dataclasses to and from plain values, so they are saved without pickle.

    Settings hold only concrete dataclasses, enums, tuples, mappings and plain values, so they are written in the
    form of a config section, enums by value, and read back through DataclassInitializer, which checks every field
    against its annotation.
    """

    @staticmethod
    def encode(value: object) -> EncodedValue:
        """
        Convert a value to plain values.

        Parameters
        ----------
        value : object
            A settings dataclass or a field value of one: enums are written by value, tuples as lists and dataclasses
            as mappings of their fields.

        Returns
        -------
        EncodedValue
            The plain value.

        Raises
        ------
        TypeError
            If a value has an unsupported type.
        """
        # Enums come first: members of string and integer enums are also strings and integers.
        if isinstance(value, Enum):
            return SettingsCodec.encode(cast(object, value.value))
        if value is None or isinstance(value, bool | int | float | str):
            return value
        if isinstance(value, tuple | list):
            items: tuple[object, ...] | list[object] = cast(tuple[object, ...] | list[object], value)
            return [SettingsCodec.encode(item) for item in items]
        if isinstance(value, Mapping):
            mapping: Mapping[object, object] = cast(Mapping[object, object], value)
            return {str(key): SettingsCodec.encode(item) for key, item in mapping.items()}
        if is_dataclass(value) and not isinstance(value, type):
            return {
                field.name: SettingsCodec.encode(cast(object, getattr(value, field.name)))
                for field in fields(value)
                if field.init
            }
        raise TypeError(f"values of type {type(value).__name__} cannot be saved.")

    @staticmethod
    def decode[T](expected_type: type[T], encoded: EncodedValue) -> T:
        """
        Rebuild a dataclass written by encode.

        Parameters
        ----------
        expected_type : type[T]
            The dataclass.
        encoded : EncodedValue
            The plain value.

        Returns
        -------
        T
            The value.

        Raises
        ------
        ValueError
            If the value is not a mapping, has unknown or missing fields, or is rejected by its class.
        TypeError
            If a field has the wrong type.
        """
        if not isinstance(encoded, dict):
            raise ValueError(f"{expected_type.__name__}: expected a mapping, got {type(encoded).__name__}")
        return DataclassInitializer.build(expected_type, encoded)
